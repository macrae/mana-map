/* Deck dossier — renders a deck's committed pilot artifacts.
 *
 * Every number on this page comes out of data/decks/<slug>/*.json. Nothing is
 * recomputed in the browser and nothing is hardcoded: the manual renders those same
 * artifacts as ◆ reproducible evidence, so a second implementation that drifted would
 * quietly break the tier contract. If a figure is missing from the artifact, the panel
 * says so rather than inventing it — the same posture build_manual.py takes with [TODO].
 *
 * Slug comes from ?deck=<slug>, which is also the first URL state this frontend has.
 */
(function () {
  'use strict';

  var BASE = '../data/decks/';

  /* THE EIGHT CHAPTERS OF THE PAGE, mirrored from `page_spec.DOSSIER_SECTIONS`.
   *
   * The order is the reading order (2026-11-02, after a UX audit found the
   * thirty-second summary four screens down and no decklist at all): where the deck
   * stands, what is in it, how it plays, then the evidence, and the analyst's
   * opinion last and SEPARATE, because a file where the opinion is mixed into the
   * record loses trust.
   *
   * PYTHON OWNS THE ORDER. This is a transcription and a test locks the two
   * together, the same contract `decklist.js` lives under. */
  var DOSSIER = [
    ['brief', 'Brief',
     'What this deck is, how it wins, and where it stands.', ['data', 'coach']],
    ['play', 'Play it',
     'The mulligan, the turns, what to do when it goes wrong, the table, and what the games have taught.', ['coach', 'data']],
    ['cards', 'The cards',
     'Every card and its copies, by job, with the lines they make.', ['verified', 'data', 'coach']],
    ['record', 'The record',
     'Every game in the pilot\'s words, every version, every branch and study.', ['coach', 'data']],
    ['instruments', 'Instruments',
     'What each instrument could see and what it read; they report, they never rule.', ['data']]
  ];

  /* ONE PLAIN NAME PER PANEL, whatever its data (2026-11-02). Five panels used to
   * change title when their artifact was missing (By the Numbers / The goldfish,
   * Sources Say / The mana, The Kill / The lines, Fetch Quests / The tutors, Bracket
   * Floor / Bracket) and the crime-file vocabulary had to be learned. The ids are
   * unchanged, because deep links and tests address them. */
  var PLAIN = {
    cover: 'At a glance', summary: 'What it is', next: 'What to do next',
    refresher: 'New since you last played it',
    // THE HANDBOOK ON THE PAGE (2026-11-22): the authored half of the Pilot's
    // Operating Handbook, which PRD v2 had left on an unlinked page.
    wins: 'How it wins', mulligan: 'Mulligan', procedures: 'The turns',
    emergencies: 'When it goes wrong', 'table-read': 'The table',
    lessons: 'Lessons from the log', 'studies-ctx': 'Studies',
    context: 'Game plan and cards by job', associates: 'Cards by deck region',
    constellation: 'Deck map', map: 'Deck map', tutors: 'What to fetch',
    mana: 'Mana base', audit: 'Deck targets',
    priors: 'Game record', logs: 'Game notes', 'pilot-notes': 'Pilot notes',
    vitals: 'Vitals', goldfish: 'Goldfish', table: 'Forge games',
    targeting: 'Who the table attacks', bracket: 'Bracket floor',
    dti: 'DeckCheck Threat Index', combos: 'Known combos', engine: 'Engine',
    kill: 'Verified lines', numbers: 'Numbers', status: 'Pipeline status',
    branches: 'Branches', 'rap-sheet': 'Version history', history: 'Change history',
    leads: 'Open leads', questions: 'Open questions', brief: 'The brief',
    asked: 'Asked and answered', ten: 'Shortlist', build: 'Build record',
    assessment: 'Assessment', log: 'Log a game'
  };

  /* Titles, promises and tiers of the panels the registry used to name. */
  var PANELS = {
    cover: ['Who, what state, and the three numbers.', ['data']],
    'rap-sheet': ['Every version this deck has been: what changed, why, and what happened.', ['data', 'coach']],
    associates: ['The 99 by the job each card does, and the ones that decide games.', ['data']],
    vitals: ['The seeded measurements, and what they do not model.', ['data']],
    priors: ['Every game played, one row, with how it ended.', ['coach']],
    logs: ["The night in summary; the pilot's own words underneath, unedited.", ['coach']],
    leads: ['What is unresolved, and which loop would settle it.', ['coach']],
    assessment: ["The custodian's current read, dated. Previous reads kept underneath.", ['coach']]
  };

  function sect(id) {
    var c = PANELS[id] || ['', []];
    return [id, PLAIN[id] || id, c[0], c[1]];
  }

  /* A panel whose promise and tiers come from `PANELS`, so the two cannot drift. */
  function section(id, accent, body) {
    var sp = sect(id);
    return panel(id, sp[1], sp[2], sp[3], accent, body);
  }

  // Panels are optional by design: a deck without decisions or a build plan shows
  // fewer panels, never an error.
  var FILES = {
    issue: 'issue.json', bracket: 'bracket_report.json',
    goldfish: 'goldfish_metrics.json', mana: 'mana_analysis.json',
    considering: 'considering.json', tutors: 'tutor_guide.json',
    buildPlan: 'build_plan.json', deckMap: 'deck_map.json',
    // The join: `deck-info --write`'s shape, composed from every other artifact.
    // The page renders it rather than re-deriving anything, so it cannot disagree
    // with the command that owns each figure. `cards.json` was fetched here for
    // years and read by nothing; it is gone.
    info: 'info.json', engine: 'engine.json', versions: 'versions.json',
    // HOW EACH GAME ENDED — authored by the pilot, keyed by log entry id.
    // Separate from `log.jsonl` because that file is append-only and eleven
    // games were logged before the field existed.
    causes: 'log_causes.json',
    // THE KNOWN LINES: every Spellbook combo inside the list and the capped
    // near misses (`deck-combos --write`). The whole file, not `info.combos`'s
    // top five — a reader who opens this panel wants all of them.
    combos: 'combos.json',
    // PRICES AS DATED EVIDENCE (`prices <slug> --write`): the cover quotes the
    // total with its source and `as_of`, never a live lookup. Opt-in and
    // network-bound, so absent is the common case and costs one swallowed 404.
    prices: 'prices.json',
    // DECKCHECK'S THREAT INDEX AS DATED EVIDENCE (`deckcheck <slug> --write`):
    // the panel beside the bracket draws the readings and the twelve grades;
    // the manifest's `has.deckcheck` says whether to expect it. Opt-in, so
    // absent is the common case and costs one swallowed 404, like prices.
    deckcheck: 'deckcheck.json',
    // Fixed filename, so no manifest entry is needed — the browser cannot
    // list `threat/` but it does not have to.
    targeting: 'threat/targeting.json'
  };

  function esc(v) {
    return String(v === undefined || v === null ? '' : v)
      .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;').replace(/'/g, '&#x27;');
  }
  function pct(x, digits) {
    return typeof x === 'number' ? (x * 100).toFixed(digits === undefined ? 1 : digits) + '%' : '—';
  }
  function num(x, digits) {
    return typeof x === 'number' ? x.toFixed(digits === undefined ? 0 : digits) : '—';
  }
  /* A difference with its sign. The decision ledger's rows called this since
   * 2026-09-29 and only branch-view.js defined it, so every deck whose ledger held
   * a Forge prediction threw `signed is not defined` and rendered NOTHING. */
  function signed(x, digits) {
    if (typeof x !== 'number') return '—';
    return (x > 0 ? '+' : '') + x.toFixed(digits === undefined ? 3 : digits);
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

  function badge(tier) {
    var g = { verified: '✓ RULES-VERIFIED', data: '◆ DATA-DERIVED', coach: '★ COACHING' };
    return '<span class="badge badge-' + tier + '">' + g[tier] + '</span>';
  }

  function meter(label, value, accent) {
    var w = Math.max(0, Math.min(1, typeof value === 'number' ? value : 0)) * 100;
    return '<div class="meter"><div class="meter-label"><span>' + esc(label) +
      '</span><span class="val">' + pct(value) + '</span></div>' +
      '<div class="meter-track"><div class="meter-fill" style="width:' + w.toFixed(1) +
      '%' + (accent ? ';background:' + accent : '') + '"></div></div></div>';
  }

  function facts(pairs) {
    var rows = pairs.filter(function (p) { return p[1] !== undefined && p[1] !== null; })
      .map(function (p) {
        return '<dt>' + esc(p[0]) + '</dt><dd>' + esc(p[1]) + '</dd>';
      }).join('');
    return '<div class="facts"><dl>' + rows + '</dl></div>';
  }

  /* SECTIONS THAT MUST NOT SHARE A COLUMN. `.panels` is a two-column grid, and
   * a record TABLE in one column wraps every cell into a stack — the rap sheet
   * rendered its card names one per line down a 250px column and read as a
   * wall. Membership is a property of the content, not of the id, but the id is
   * what the caller has. */
  var WIDE = { context: 1, kill: 1, ten: 1, cover: 1, 'rap-sheet': 1, priors: 1,
               decklist: 1, art: 1, coverage: 1, logs: 1, edit: 1,
               mulligan: 1, lessons: 1, 'table-read': 1, emergencies: 1 };

  /* WHAT FOLDS, AND HOW IT OPENS (2026-11-22). Measured on sharknado the page
   * was 72 screens and 33 panels with nothing folded, and the handbook was not
   * on it. Now one screen is open — the brief, the mulligan, the lessons, the
   * list, the game record — and every other panel sits behind its title with a
   * one-line count. The panel element stays a <section id="panel-…"> so deep
   * links, selectors and tests hold; the fold is a <details> inside it. A panel
   * not named here is plain. `branches` is decided at render: open while a
   * branch is in flight. */
  var FOLDS = {
    next: 'closed',
    procedures: 'closed', emergencies: 'closed', 'table-read': 'closed',
    tutors: 'closed', 'pilot-notes': 'closed',
    context: 'closed', combos: 'closed', kill: 'closed', associates: 'closed',
    constellation: 'closed', art: 'closed',
    logs: 'closed', history: 'closed', 'rap-sheet': 'closed', leads: 'closed',
    questions: 'closed', brief: 'closed', build: 'closed', assessment: 'closed',
    asked: 'closed', ten: 'closed', 'studies-ctx': 'closed',
    edit: 'closed',
    mana: 'closed', audit: 'closed', vitals: 'closed', goldfish: 'closed',
    table: 'closed', targeting: 'closed', bracket: 'closed', dti: 'closed',
    engine: 'closed', numbers: 'closed'
  };
  /* The one line a folded panel shows beside its title: a count, never a
   * figure that goes stale. A panel sets its own before it returns. */
  var FOLD_NOTES = {};
  function foldNote(id, text) { FOLD_NOTES[id] = text; }

  function panel(id, title, promise, tiers, accent, body) {
    // A branch's roster names the branch; every other title is the plain one.
    var shownTitle = (PLAIN[id] && String(title).indexOf(' — branch ') < 0) ? PLAIN[id] : title;
    var fold = FOLDS[id];
    var titleHtml = '<h3 class="panel-title">' + esc(shownTitle) + '</h3>';
    var promiseHtml = '<div class="promise">' + esc(promise) + ' ' +
      tiers.map(badge).join(' ') + '</div>';
    var open = '<section class="panel' + (WIDE[id] ? ' wide' : '') + (fold ? ' fold' : '') +
      '" id="panel-' + id + '" style="--accent:' + accent + '">';
    if (!fold) return open + titleHtml + promiseHtml + body + '</section>';
    return open + '<details' + (fold === 'open' ? ' open' : '') + '><summary>' + titleHtml +
      (FOLD_NOTES[id] ? '<span class="fold-note">' + esc(FOLD_NOTES[id]) + '</span>' : '') +
      '</summary>' + promiseHtml + body + '</details></section>';
  }

  /* A deep link to a folded panel opens it: the hash names the <section>, the
   * fold is the <details> inside, and a closed fold scrolled into view is a
   * title with nothing under it. On load and on every hash change. */
  function openHash() {
    var id = (location.hash || '').slice(1);
    var el = id ? document.getElementById(id) : null;
    if (!el) return;
    var det = el.querySelector(':scope > details');
    if (det) det.open = true;
    var up = el.parentElement;
    while (up) { if (up.tagName === 'DETAILS') up.open = true; up = up.parentElement; }
  }

  // ── Panels ───────────────────────────────────────────────────────────

  /* ── An absent section says what it is and how to get it ────────────────
   *
   * Every panel below opened with `if (!x) return ''`, so a section with no
   * artifact VANISHED. On a deck with everything that is right — the page shows
   * what has been measured. On a deck you built five minutes ago it is wrong in
   * a way that matters: `zur-enchantress` rendered nine fewer sections than
   * `radagast` and said nothing about the difference, so a NEW deck was
   * indistinguishable from a BROKEN one, and the page gave no hint that the
   * missing half is a sequence you can walk.
   *
   * The command comes from `deck_status.STAGES` by way of `info.status.todo`.
   * It is deliberately NOT a lookup table here: that sequence is the one thing
   * `deck_status` exists to be the single statement of, and a copy in JavaScript
   * would be the second — free to drift, and drifting silently.
   */
  function todoFor(d, stage) {
    var todo = (((d.info || {}).status || {}).todo) || [];
    for (var i = 0; i < todo.length; i++) if (todo[i].stage === stage) return todo[i];
    return null;
  }

  /* A command you can take away. There is no Run button: these write tracked
   * artifacts and some of them cost 45 minutes or a quarter of a million
   * tokens, so the page hands you the line rather than spending on your behalf.
   */
  function command(how) {
    if (!how) return '';
    if (how.indexOf('AUTHORED:') === 0) {
      return '<p class="ev todo-authored">' + esc(how) + '</p>';
    }
    return '<button class="todo-cmd" title="Copy" onclick="Deck.copy(this)">' +
      '<code>' + esc(how) + '</code><span class="todo-copy">copy</span></button>';
  }

  /* What the local server will run, if there is one. Populated once, from the
   * server's own table — the page does not decide what is cheap enough to
   * press, because that judgement belongs beside the commands. */
  var measures = null;
  var drafts = [];          // authored files the server will DRAFT, never author
  var deckCards = {};       // name -> the open deck's cards.json row (its sleeved printing)

  function runnable(d, stage) {
    if (!measures || !measures[stage] || !window.Api || !Api.ready) return null;
    var m = measures[stage];
    // `needs` is reported, not assumed. A button that fails because of an
    // unstated dependency is worse than one that explains itself, and two of
    // the four measurements genuinely have an order.
    var missing = (m.needs || []).filter(function (n) {
      var stem = n.replace('.json', '');
      var byArtifact = { goldfish_targets: 'targets', goldfish_metrics: 'goldfish' };
      var s = byArtifact[stem];
      return s ? todoFor(d, s) !== null : false;
    });
    return { what: m.what, blockedBy: missing };
  }

  /* THE ONE PLACE A MISSING THING IS SAID (2026-11-02).
   *
   * Thirteen of a new deck's twenty-two sections held no content, and the page spent
   * most of its length on what was not there. Every absence is still STATED, which
   * is what keeps an unplayed deck distinguishable from a broken one, but once, in
   * the strip at the foot, under the panel's own id so a deep link still lands.
   * Two kinds, never merged: `na` (this format has no such measure, so no command is
   * offered) and `todo` (it can be made). A second report for the same id adds its
   * action to the first rather than repeating the row. */
  var missing = [];
  function reportMissing(row) {
    var was = missing.filter(function (m) { return m.id === row.id; })[0];
    if (!was) { missing.push(row); return; }
    was.action = was.action || row.action || '';
    was.how = was.how || row.how || '';
    was.html = was.html || row.html || '';
  }

  function absent(id, title, promise, accent, stage, d, what) {
    var t = todoFor(d, stage);
    // Not a lifecycle stage, or the deck has it and something else is wrong:
    // stay silent rather than inventing a reason.
    if (!t) return '';
    var run = runnable(d, stage);
    var action = '';
    if (run && !run.blockedBy.length) {
      action = '<button class="todo-run" onclick="Deck.measure(this, ' +
        JSON.stringify(d.slug).replace(/"/g, '&quot;') + ', ' +
        JSON.stringify(stage).replace(/"/g, '&quot;') + ')">Measure it now</button>';
    } else if (run) {
      /* A BLOCKED PANEL THAT CAN UNBLOCK ITSELF SAYS SO.
       *
       * "Needs goldfish_targets.json first" is true and is a dead end: that
       * file is authored, and the pilot's next act was to invent a JSON shape
       * from nothing. The server will DRAFT it — derived from contained combo
       * lines and role axes, marked as a draft, and reported as an unedited
       * scaffold by the validator on every run until somebody rewrites it. So
       * the blocker becomes the button, and the button is honest about handing
       * back a draft rather than an answer. */
      var blocker = { 'goldfish_targets.json': 'targets' }[run.blockedBy[0]];
      action = '<p class="ev todo-blocked">Needs ' + esc(run.blockedBy.join(', ')) +
        ' first.</p>';
      if (blocker && drafts.indexOf(blocker) !== -1 && todoFor(d, blocker)) {
        action += '<button class="todo-run todo-draft" onclick="Deck.draft(this, ' +
          JSON.stringify(d.slug).replace(/"/g, '&quot;') + ', ' +
          JSON.stringify(blocker).replace(/"/g, '&quot;') +
          ')">Draft it — a starting file to edit</button>';
      }
    }
    reportMissing({ id: id, kind: 'todo', title: PLAIN[id] || title,
                    what: what || t.what, action: action, how: t.how });
    return '';
  }

  /* ── THE FORMAT: what kind of deck this page is about ──────────────────
   *
   * From `info.json`'s `format` (deck-info writes it), then the manifest entry's,
   * then Commander — every deck that predates the field is one. The spec is
   * `window.FORMAT_SPECS` (api.js), which mirrors `pilot/formats.py` under a test.
   */
  function formatKey(d) {
    return String(((d && d.info) || {}).format || ((d && d.entry) || {}).format || 'commander')
      .toLowerCase();
  }
  function specOf(d) { return window.formatSpec(formatKey(d)); }

  /* "The 99" / "The 60" — the main deck less its commanders, never a literal. */
  function theN(d) {
    var s = specOf(d);
    return 'The ' + (s.size - s.commanders);
  }

  /* ── NOT APPLICABLE, as opposed to NOT YET ─────────────────────────────
   *
   * `absent()` is a call to action: it names the command that would fill the
   * panel. On a 60-card deck the goldfish, Forge and the bracket are not missing —
   * they are Commander-only, and the command `absent()` would hand over is one the
   * bench REFUSES for this format. So these panels say what is true instead: not
   * measured for this format, and why. No command, no button, no todo styling —
   * nothing to do here is the answer. */
  function na(id, title, promise, accent, d, why) {
    var s = specOf(d);
    reportMissing({ id: id, kind: 'na', title: PLAIN[id] || title,
      html: '<p class="ev na-line">Not measured for ' + esc(s.name) + ': ' +
            esc(why || 'the goldfish and Forge are Commander-only.') + '</p>' });
    return '';
  }

  /* An absence with its own sentence, for the panels that are not lifecycle stages. */
  function noted(id, what, how) {
    reportMissing({ id: id, kind: 'todo', title: PLAIN[id] || id, what: what, how: how || '' });
    return '';
  }

  function coveragePanel(d) {
    // Both come from one stage and one command, so they are one row.
    if (missing.some(function (m) { return m.id === 'map'; })) {
      missing = missing.filter(function (m) { return m.id !== 'associates'; });
    }
    var rows = function (kind) {
      return missing.filter(function (m) { return m.kind === kind; }).map(function (m) {
        return '<li class="cg-row" id="panel-' + esc(m.id) + '">' +
          '<span class="cg-t">' + esc(m.title) + '</span>' +
          (m.html || '<span class="ev cg-what">' + esc(m.what || '') + '</span>') +
          (m.action || '') + (m.how ? command(m.how) : '') + '</li>';
      }).join('');
    };
    var todo = rows('todo'), nope = rows('na');
    var status = statusPanel(d), log = d.ctxChangelog || '';
    if (!todo && !nope && !status && !log) return '';
    var body = '';
    if (nope) body += '<h4 class="cg-h">Does not apply to ' + esc(specOf(d).name) + '</h4><ul class="cg-list">' + nope + '</ul>';
    if (todo) body += '<h4 class="cg-h">Not made yet</h4><ul class="cg-list">' + todo + '</ul>';
    if (status) body += '<details class="cg-fold"><summary>Pipeline status</summary>' + status + '</details>';
    if (log) body += '<details class="cg-fold"><summary>Context changelog</summary><div class="ctx-body">' + log + '</div></details>';
    return panel('coverage', 'Not on this deck yet',
      'Everything this page has no content for, said once.', [], 'var(--rule)', body);
  }

  /* ── THE BRIEF: what the deck is TRYING to be ──────────────────────────
   *
   * A staged, tracked artifact that had no surface anywhere. `deck_status`
   * reports it, `build_deck` consumes it, and neither `info.json` nor this page
   * had ever shown one — so the only way to read a deck's own intent was to open
   * the JSON. It is rendered FIRST among the reference panels because it is the
   * thing every other panel is evidence for or against.
   *
   * It carries NO tier badge on purpose. A brief is neither measured (◆) nor
   * rules-verified (✓) — it is authored intent, and giving it a badge would put
   * an evidence mark on a statement of what somebody wants.
   *
   * THE DECK AND ITS BRIEF MAY DISAGREE, and during a refactor they always do.
   * The panel says so rather than implying the 99 already matches.
   */
  /* ── BRANCHES: a candidate 99 the pilot cannot yet sleeve ──────────────
   *
   * Sits beside the brief, because a branch is what the brief looks like as a
   * list. It renders the four-way sourcing split and, above all, THE BUY LIST —
   * the question a pilot actually has in front of a candidate deck is "what is
   * this going to cost me", and until now nothing answered it anywhere.
   *
   * No tier badge, same reason as the brief: a branch is intent, not evidence.
   */
  /* NO OWNERSHIP ON THE ROW (2026-11-22). The pull list, the four sourcing
   * counts and the "N to source" badge are gone with the ownership layer: a
   * branch row says what the list would change and what was decided, never
   * where a card is. A proposal still shows the version it was accepted as. */
  function branchBadge(b) {
    if (b.proposal && b.proposal.as_version) {
      return '<span class="branch-ok">\u2192 ' + esc(b.proposal.as_version) + '</span>';
    }
    return '';
  }

  // EVERY STATE GETS A BADGE (2026-10-19). An OPEN branch used to show only
  // "N to source", so the one live experiment read like a shopping list and a
  // rejected one read like an open one. The state is `deck_branch.branch_state`'s
  // word, derived when info.json was written; this only prints it.
  // ONE HOME (2026-10-20): `window.branchStateBadge` in api.js; the workbench's
  // git-style block and the branch page print the same badge from it.
  function stateBadge(b) {
    return window.branchStateBadge(b);
  }

  function branchDecided(b) {
    return /^(MERGED|REJECT|WITHDRAW)/.test(String(b.state || ''));
  }

  function branchFigures(b) {
    var o = b.objective || {}, g = b.objective_grade || {}, v = b.verdict || {};
    var rows = [];
    if (o.axis) rows.push(['objective', o.axis + ' ' + o.op + ' ' + o.value + (g.state ? ' \u2192 ' + g.state : '')]);
    if (v.state) rows.push(['net change', v.state + ' (' + (v.rose || 0) + ' rose, ' + (v.fell || 0) + ' fell'
                                          + (v.no_call ? ', ' + v.no_call + ' no call' : '') + ')'
                                          + (b.measured === false ? ' \u2014 STALE, the branch list moved' : '')]);
    else rows.push(['net change', 'not measured']);
    if (b.cast_proofs) rows.push(['Forge\u2019s AI', b.cast_proofs.played + ' played, ' + b.cast_proofs.held + ' held, '
                                                   + b.cast_proofs.unplayed + ' unplayed']);
    if (b.blind_spots && b.blind_spots.length) rows.push(['the goldfish cannot see', b.blind_spots.join(', ')]);
    if (b.stacks && b.stacks.length) rows.push(['proven on this branch', b.stacks.map(function (h) {
      return h.id + (h.checker ? ' (' + h.checker + ')' : ''); }).join(', ')]);
    return rows;
  }

  function branchPanel(d) {
    var bs = ((d.info || {}).branches) || [];
    if (!bs.length) return '';
    var row = function (b) {
      if (b.unreadable) {
        return '<div class="branch"><h3>' + esc(b.name) +
               '</h3><p class="ev">This branch\u2019s list will not parse.</p></div>';
      }
      // THE DOSSIER SUMMARISES; branch.html decides. This panel is about a deck
      // that EXISTS and a branch is a proposal, so the decision surface is its
      // own page and this links to it rather than growing into the busiest
      // panel here.
      var href = 'branch.html?deck=' + encodeURIComponent(d.slug) +
                 '&branch=' + encodeURIComponent(b.name);
      var out = '<div class="branch' + (branchDecided(b) ? ' branch-decided' : '') + '"><h3><a href="' + href + '">' + esc(b.name) +
        '</a> ' + stateBadge(b) + ' ' +
        branchBadge(b) + '</h3>';
      if (b.why) out += '<p class="branch-why">' + esc(b.why) + '</p>';
      out += facts(branchFigures(b).concat([
        ['opened', b.opened || '\u2014'],
        ['vs the current list', '+' + b.add + ' \u2212' + b.out],
        ['size', String(b.size)],
      ]));
      out += '<p class="ev branch-note">A branch is a candidate list, not the deck. ' +
             'It merges on the pilot\u2019s word \u2014 ' +
             '<code>deck-branch ' + esc(d.slug) + ' merge ' + esc(b.name) + '</code>.<br>' +
             '<a href="' + href + '">The net change, and whether it met its ' +
             'objective \u2192</a></p>';
      return out + '</div>';
    };
    // LIVE FIRST, DECIDED FOLDED (2026-10-19). info.json's rows arrive newest
    // first; the merged, rejected and withdrawn ones sit under one disclosure
    // so the rack is the work in flight, not the ledger.
    var live = bs.filter(function (b) { return !branchDecided(b); });
    var decided = bs.filter(branchDecided);
    var body = live.map(row).join('');
    if (decided.length) {
      body += '<details class="branch-decided-fold"><summary>decided (' + decided.length + ')</summary>'
            + decided.map(row).join('') + '</details>';
    }
    if (!live.length && !decided.length) return '';
    // NAMED FOR WHAT THEY ARE, and named so the pilot can find them: "Branches"
    // is the word he uses, and the rack sits right after NEXT because a branch
    // is the deck's next decision.
    foldNote('branches', live.length + ' in flight \u00b7 ' + decided.length + ' decided');
    return panel('branches', 'Branches',
                 'Candidate lists that are NOT this deck \u2014 the work in flight, newest first. '
                 + 'Each links to its own page: the objective and whether it was met, the paired '
                 + 'net change, what the goldfish and Forge\u2019s AI could not see, the bill.',
                 [], '#7ba05b', body);
  }

  /* ── THE ROSTER: the whole list, grouped like The 99 ───────────────────
   *
   * The dossier could show you a picture of the deck (the constellation), what
   * it is trying to be (the brief) and what it costs (the branch) — and never
   * the cards. `cards.json` was dropped from this page's fetches years ago as
   * "read by nothing", and nothing replaced it.
   *
   * IT IS THE CONSTELLATION'S OTHER FORM, not a second artifact. Both read
   * `deck_map.json`, both group by city, and both take their colour from
   * `CITY_INK` AT THE SAME INDEX — which is the load-bearing part, copied from
   * `design.py:city_head`'s argument: a grid grouped by city under plain
   * headings is a second taxonomy the reader has to reconcile with the picture
   * beside it. Same ink, same index, by construction.
   *
   * NO ENGINE-STAGE CHIPS, unlike the printed `card_tile`. A branch inherits the
   * DECK's `engine.json`, which describes the old list, so a stage chip on a
   * card the model never placed would be a claim nobody made.
   */
  function rosterFor(d) {
    // A branch roster when there is one, otherwise the deck's own. The branch is
    // the more interesting answer: it is the list you cannot yet sleeve.
    var bs = ((d.info || {}).branches) || [];
    var b = bs.filter(function (x) { return !x.unreadable && x.cards && !branchDecided(x); })[0];
    if (b && d.branchMap) return { map: d.branchMap, branch: b };
    return { map: d.deckMap, branch: null };
  }

  function cardRef(name, prov, tag) {
    // Hover preview is CSS-only, the way the manual does it — no positioning
    // code, no tooltip layer. The image comes from `Shell.cardImageUrl`, which
    // already carries the double-faced-card front-face retry.
    //
    // THE HREF IS `Shell.cardHref`, NOT A SECOND OPINION ABOUT SCRYFALL'S URL
    // FORMAT. This anchor had no `href` at all — it was a `tabindex` hook for
    // the hover, so the roster showed you a card and could not take you to one.
    // branch.html renders its names through `Shell.cardLink`, which builds the
    // same URL; the two presentations differ (that page has no room for a
    // 488px pop beside sixty diff rows) but the destination is defined once.
    /* `data-src`, NOT `src`+`loading="lazy"`. THE PREVIEW NEVER LOADED.
     *
     * `.card-pop` is `display:none` until its link is hovered, and a lazy image
     * inside a `display:none` box is never laid out, so it never intersects
     * anything and the browser never fetches it — revealing it on hover does not
     * re-arm it either. Measured on this panel: 89 pops, **0 loaded**, while the
     * identical URL through `new Image()` returned 488x680 immediately. Every
     * card preview on the dossier was an empty 244px-wide box.
     *
     * So the fetch is tied to the gesture that reveals it: `hoverArt` below
     * promotes `data-src` on the first mouseover or focus. That is also strictly
     * better than the eager version it replaces — 89 card images were being
     * declared on every dossier load to show at most one. */
    // THE DECK'S OWN ROW, when the page has cards.json: the pop then shows the
    // printing the pilot sleeves rather than Scryfall's default for the name.
    var url = (window.Shell && Shell.cardImageUrl)
      ? Shell.cardImageUrl(name, 'normal', deckCards[name]) : null;
    var pop = url ? '<img class="card-pop" data-src="' + esc(url) + '" alt="' +
      esc(name) + '">' : '';
    // A branch roster marks what the branch brings and nothing about where a
    // card is (2026-11-22: no ownership).
    var mark = '', tail = '';
    if (prov && prov.is_new) mark = '<span class="rost-new" title="new in this branch">+</span>';
    var href = (window.Shell && Shell.cardHref)
      ? ' href="' + esc(Shell.cardHref(name)) + '" target="_blank" rel="noopener"'
      : '';
    return '<li class="rost-row">' + mark +
      '<a class="cardref"' + href + ' tabindex="0">' + esc(name) + pop + '</a>' +
      (tag || '') + tail + '</li>';
  }

  /* ONE DELEGATED PAIR FOR THE WHOLE PAGE, wired once at module load: the
   * roster is re-rendered on every deck switch, so anything bound to its
   * elements would have to be re-bound and one path would eventually forget.
   *
   * `mouseover` and `focusin` both bubble (unlike `mouseenter`/`focus`), which
   * is what makes delegation possible, and covers the keyboard: `a.cardref`
   * carries `tabindex`, and `:focus` shows the pop, so a focused card that
   * never fetched its art would have the identical empty box.
   *
   * The DFC front-face retry rides along through `Shell.wireCardArt` — the
   * corpus keys "A // B" and Scryfall 404s on it, and `onImageError` needs the
   * `alt` to hold the name, which is why `cardRef` now sets one. */
  function hoverArt(ev) {
    var a = ev.target && ev.target.closest && ev.target.closest('a.cardref');
    if (!a) return;
    var im = a.querySelector('img.card-pop[data-src]');
    if (!im) return;
    im.src = im.getAttribute('data-src');
    im.removeAttribute('data-src');
  }
  document.addEventListener('mouseover', hoverArt, { passive: true });
  document.addEventListener('focusin', hoverArt, { passive: true });
  // `error` does not bubble, so the retry listens in the capture phase.
  if (window.Shell && Shell.wireCardArt) Shell.wireCardArt(document.body);

  /* THE DECK CONTEXT. `context-md.js` renders the markdown (escaped; card links
   * become `a.cardref` with the page's hover art), then `wireContext` adds the
   * Cards-by-role filter once the panel is in the DOM. Absent says how to make one. */
  /* The rendered document, cut at its `##` headings, so each part can sit with the
   * evidence it belongs to rather than as one 3,400-pixel panel on top of the page.
   * Text is moved, never altered. */
  function contextParts(d) {
    if (!d.context || !window.ContextMD) return null;
    var html = ContextMD.render(d.context, {
      skipTitle: true,
      cardImageUrl: function (n) {
        return (window.Shell && Shell.cardImageUrl) ? Shell.cardImageUrl(n, 'normal', deckCards[n]) : null;
      }
    });
    var cut = html.split(/(?=<h3 class="ctx-h" data-section=")/);
    var out = { lead: '', order: [], by: {} };
    cut.forEach(function (chunk) {
      var m = /^<h3 class="ctx-h" data-section="([^"]+)">[\s\S]*?<\/h3>\n?/.exec(chunk);
      if (!m) { out.lead += chunk; return; }
      out.order.push(m[1]);
      out.by[m[1]] = { whole: chunk, body: chunk.slice(m[0].length) };
    });
    return out;
  }

  function ctxPanel(id, promise, tiers, accent, html) {
    return panel(id, PLAIN[id], promise, tiers, accent, '<div class="ctx-body">' + html + '</div>');
  }

  /* What the deck is, from the Context's own Summary: the first two paragraphs
   * open, the rest and the generated facts (version, bracket floor, DTI,
   * combos) behind one fold. The brief is a screen, not a chapter. */
  function summaryPanel(d) {
    var c = d.ctxParts;
    if (!c || !c.by.summary) return '';
    var ps = c.by.summary.body.split(/(?=<p>)/);
    var lead = ps.slice(0, 2).join(''), rest = ps.slice(2).join('');
    var facts = c.lead ? '<div class="ctx-facts">' + c.lead + '</div>' : '';
    return ctxPanel('summary', 'What the deck is, by the Context Keeper.', ['coach', 'data'], '#c4a747',
      lead + ((rest || facts)
        ? '<details class="m-detail"><summary>the rest, and the facts</summary>' + rest + facts + '</details>'
        : ''));
  }

  /* One Context section's body, for a panel that folds it inside its own. */
  function ctxBody(d, slug) {
    var c = d.ctxParts;
    return (c && c.by[slug]) ? c.by[slug].body : '';
  }

  function contextPanel(d) {
    var c = d.ctxParts;
    if (!c) {
      return noted('context', 'No Deck Context yet: the game plan and every card by its job.',
        'manamap pilot context ' + d.slug + ' --scaffold');
    }
    // Everything the other chapters do not claim stays here, so a new heading
    // written by the Keeper can never fall off the page.
    var claimed = { summary: 1, numbers: 1, 'pilot-notes': 1, 'change-history': 1,
                    'open-questions': 1, 'context-changelog': 1, studies: 1 };
    foldNote('context', c.order.filter(function (k) { return !claimed[k]; }).length + ' section(s)');
    var body = c.order.filter(function (k) { return !claimed[k]; })
      .map(function (k) { return c.by[k].whole; }).join('');
    return panel('context', PLAIN.context,
      'How the deck plays, every card by its job. Prose by the Context Keeper.',
      ['coach', 'data'], '#c4a747', '<div class="ctx-body">' + body + '</div>');
  }

  function ctxPart(d, id, slug, promise, tiers) {
    var c = d.ctxParts;
    return (c && c.by[slug]) ? ctxPanel(id, promise, tiers, '#c4a747', c.by[slug].body) : '';
  }

  /* ── THE DECKLIST: the thing a researcher came for, and it was not on the page ──
   *
   * No copy count appeared anywhere: "3 Penumbra Spider" was not in the rendered text
   * of any deck. Rows are `cards.json`'s, split by card type by default (the pilot's
   * choice, 2026-11-02), alphabetical inside each group. The curve counts copies from the same rows, lands
   * excluded, and carries nothing the list beside it does not. */
  function isLand(c) { return /\bLand\b/.test(String(c.type_line || '').split('//')[0]); }
  function qty(c) { return c.quantity || 1; }
  function dlRow(c) {
    return '<li class="dl-row"><span class="dl-q">' + esc(qty(c)) + '</span>' +
      cardRef(c.name).replace(/^<li[^>]*>|<\/li>$/g, '') +
      (c.mana_cost ? '<span class="dl-c">' + esc(c.mana_cost) + '</span>' : '') + '</li>';
  }
  function dlBlock(title, rows) {
    if (!rows.length) return '';
    var n = rows.reduce(function (t, c) { return t + qty(c); }, 0);
    return '<div class="dl-block"><h4 class="dl-h">' + esc(title) + ' <span class="dl-n">' + n +
      '</span></h4><ul class="dl-list">' + rows.map(dlRow).join('') + '</ul></div>';
  }
  function byName(a, b) { return a.name < b.name ? -1 : a.name > b.name ? 1 : 0; }

  /* EVERY CARD IN ONE GROUP, so the counts add up to the deck. A card with two types
   * sits under the first of these it has: an Artifact Creature is a Creature, because
   * that is how it plays. A double-faced card goes by its front face. */
  var TYPE_GROUPS = [['Land', 'Lands'], ['Creature', 'Creatures'],
                     ['Planeswalker', 'Planeswalkers'], ['Battle', 'Battles'],
                     ['Instant', 'Instants'], ['Sorcery', 'Sorceries'],
                     ['Enchantment', 'Enchantments'], ['Artifact', 'Artifacts']];
  var TYPE_ORDER = ['Creature', 'Planeswalker', 'Battle', 'Instant', 'Sorcery',
                    'Enchantment', 'Artifact', 'Other', 'Land'];
  function typeOf(c) {
    var front = String(c.type_line || '').split('//')[0];
    for (var i = 0; i < TYPE_GROUPS.length; i++) {
      if (new RegExp('\\b' + TYPE_GROUPS[i][0] + '\\b').test(front)) return TYPE_GROUPS[i][0];
    }
    return 'Other';
  }
  function typeLabel(t) {
    var hit = TYPE_GROUPS.filter(function (g) { return g[0] === t; })[0];
    return hit ? hit[1] : t;
  }

  function dlView(d, view) {
    var cards = ((d.cards || {}).cards || []);
    var main = cards.filter(function (c) { return !c.is_commander; });
    var head = dlBlock('Commander', cards.filter(function (c) { return c.is_commander; }));
    var side = ((d.cards || {}).sideboard || []).slice().sort(byName);
    var tail = dlBlock('Sideboard', side);
    if (view === 'type') {
      return head + TYPE_ORDER.map(function (t) {
        return dlBlock(typeLabel(t), main.filter(function (c) { return typeOf(c) === t; }).sort(byName));
      }).join('') + tail;
    }
    if (view === 'cost') {
      var nonland = main.filter(function (c) { return !isLand(c); });
      var costs = {};
      nonland.forEach(function (c) { var k = Math.min(7, Math.round(c.cmc || 0)); (costs[k] = costs[k] || []).push(c); });
      return head + Object.keys(costs).map(Number).sort(function (a, b) { return a - b; }).map(function (k) {
        return dlBlock(k === 7 ? '7+ mana' : k + ' mana', costs[k].sort(byName));
      }).join('') + dlBlock('Lands', main.filter(isLand).sort(byName)) + tail;
    }
    return head + dlBlock('Non-lands', main.filter(function (c) { return !isLand(c); }).sort(byName)) +
      dlBlock('Lands', main.filter(isLand).sort(byName)) + tail;
  }

  function curveHtml(d) {
    var counts = {}, max = 0;
    ((d.cards || {}).cards || []).forEach(function (c) {
      if (isLand(c) || c.is_commander) return;
      var k = Math.min(7, Math.round(c.cmc || 0));
      counts[k] = (counts[k] || 0) + qty(c);
      if (counts[k] > max) max = counts[k];
    });
    if (!max) return '';
    var bars = [0, 1, 2, 3, 4, 5, 6, 7].filter(function (k) { return k > 0 || counts[0]; }).map(function (k) {
      var n = counts[k] || 0, label = k === 7 ? '7+' : String(k);
      return '<div class="dl-bar" title="' + n + ' cost ' + label + '"><span class="dl-bar-n">' + (n || '') +
        '</span><span class="dl-bar-f" style="height:' + Math.round(n / max * 64) + 'px"></span>' +
        '<span class="dl-bar-k">' + label + '</span></div>';
    }).join('');
    return '<div class="dl-curve" role="img" aria-label="Mana curve: copies at each mana value, lands excluded">' +
      '<div class="dl-curve-t">Mana curve <span class="ev">copies by mana value, no lands</span></div>' +
      '<div class="dl-bars">' + bars + '</div></div>';
  }

  /* CHANGE IT (2026-12-10): Build's editing, on the page the deck is read on. The atlas's
   * Build mode is gone; what came here is the tray (`deck-edit.js`: add, cut, swap, the
   * numbers that follow, undo, redo, save a version; a sleeved list starts a branch) and one
   * box to find a card by name. Every rule about what is legal is Python's
   * (`deck_edit.plan`); this panel draws what the tray says. Folded until asked for. */
  function editPanel(d) {
    var e = d.entry || {};
    if (!window.DeckEdit || !((d.cards || {}).cards || []).length) return '';
    var rung = window.deckRung ? window.deckRung(e) : null;
    foldNote('edit', e.status ? 'archived: read only'
      : rung === 'sleeved' ? 'sleeved: a change starts a branch' : 'add, cut, swap, save a version');
    return panel('edit', 'Change it',
      rung === 'sleeved' ? 'This list is sleeved, so a change is staged on a branch.'
                         : 'A change lands on the list; undo takes it back; save a version when it is right.',
      ['data'], 'var(--phosphor)',
      '<div class="de-host">' +
        '<div class="de-find"><input id="deSearch" type="search" autocomplete="off" spellcheck="false" ' +
          'placeholder="A card to add, cut or swap" aria-label="Find a card by name">' +
          '<ul class="de-found" id="deFound"></ul></div>' +
        '<div id="deTrayHost"></div>' +
      '</div>');
  }

  function wireEdit(d) {
    var host = document.getElementById('deTrayHost');
    if (!host || !window.DeckEdit) return;
    var rows = ((d.cards || {}).cards || []).filter(function (c) { return !c.sideboard && c.board !== 'side'; });
    var names = rows.map(function (c) { return c.name; });
    var inDeck = {};
    names.forEach(function (n) { inDeck[n] = 1; });
    var active = {
      spec: specOf(d), info: d.info || null, listSha: (d.cards || {}).decklist_sha256 || null,
      copies: rows.reduce(function (n, c) { return n + (c.quantity || 1); }, 0)
    };
    var paintTray = function () { host.innerHTML = DeckEdit.trayHtml(); };
    DeckEdit.attach(d.entry, active, {
      render: paintTray,
      hasCard: function (n) { return !!inDeck[n]; },
      // The list on disk moved and its artifacts were rebuilt: every panel on this page is
      // now about an older list, so read the page again and land back here.
      reload: function () {
        location.hash = 'panel-edit';
        location.reload();
        return new Promise(function () {});
      }
    });
    paintTray();

    var input = document.getElementById('deSearch'), found = document.getElementById('deFound');
    var seq = 0, timer = null;
    var li = function (name, type, here) {
      return '<li><span class="de-f-name">' + esc(name) + '</span>' +
        (here ? '<span class="de-f-in">in the deck</span>' : '') +
        '<span class="de-f-type">' + esc(type || '') + '</span>' + DeckEdit.cardButtons(name) + '</li>';
    };
    var search = function () {
      var q = input.value.trim().toLowerCase(), mine = ++seq;
      if (q.length < 2) { found.innerHTML = ''; return; }
      var here = names.filter(function (n, i) { return n.toLowerCase().indexOf(q) >= 0 && names.indexOf(n) === i; }).slice(0, 6);
      var draw = function (others) {
        if (mine !== seq) return;
        found.innerHTML = here.map(function (n) { return li(n, (deckCards[n] || {}).type_line, true); }).join('') +
          others.map(function (c) { return li(c.name, c.type_line, false); }).join('') ||
          '<li class="de-found-none">No card by that name.</li>';
      };
      draw([]);
      if (!window.Api || !Api.ready) return;
      Api.call('card-names', { q: q, limit: 10 }).then(function (r) {
        draw((r.cards || []).filter(function (c) { return !inDeck[c.name]; }));
      }).catch(function () {});
    };
    input.addEventListener('input', function () { clearTimeout(timer); timer = setTimeout(search, 160); });
  }

  function decklistPanel(d) {
    var cards = ((d.cards || {}).cards || []);
    if (!cards.length) return noted('decklist', 'No card data for this list yet.', 'manamap pilot fetch-deck ' + d.slug);
    return panel('decklist', theN(d), 'Every card and how many copies. Hover a name for the card.',
      ['data'], 'var(--tier-data)',
      '<div class="dl-tools" role="group" aria-label="Sort the list">' +
        '<button class="dl-view is-on" data-view="type">By type</button>' +
        '<button class="dl-view" data-view="alpha">A to Z</button>' +
        '<button class="dl-view" data-view="cost">By cost</button>' +
        '<button class="dl-view" data-view="job" hidden>By job</button></div>' +
      '<div class="dl-grid"><div class="dl-cols" id="dlCols">' + dlView(d, 'type') + '</div>' +
      '<div class="dl-side">' + curveHtml(d) + moxfieldExport() + '</div></div>');
  }

  /* BY JOB IS THE CONTEXT'S OWN GROUPING, read off the panel it rendered into, so a
   * second classification cannot appear here. A card with two jobs is listed twice,
   * as it is there, and the button stays hidden on a deck with no Context. */
  function wireDecklist(d) {
    var root = document.getElementById('panel-decklist');
    if (!root) return;
    var byCard = {};
    ((d.cards || {}).cards || []).forEach(function (c) { byCard[c.name] = c; });
    function jobs() {
      var out = [];
      Array.prototype.forEach.call(document.querySelectorAll('#panel-context .ctx-role'), function (role) {
        var h = role.querySelector('h4');
        if (!h) return;
        var cur = { title: h.textContent, rows: [] };
        Array.prototype.forEach.call(role.querySelectorAll('a.cardref'), function (a) {
          var c = byCard[a.getAttribute('data-card')];
          if (c && cur.rows.indexOf(c) < 0) cur.rows.push(c);
        });
        out.push(cur);
      });
      return out.filter(function (g) { return g.rows.length; });
    }
    var groups = jobs(), jobBtn = root.querySelector('[data-view=job]');
    if (groups.length && jobBtn) jobBtn.hidden = false;
    root.querySelector('.dl-tools').addEventListener('click', function (ev) {
      var b = ev.target.closest('.dl-view');
      if (!b) return;
      Array.prototype.forEach.call(root.querySelectorAll('.dl-view'), function (x) { x.classList.toggle('is-on', x === b); });
      var v = b.getAttribute('data-view');
      document.getElementById('dlCols').innerHTML = v === 'job'
        ? groups.map(function (g) { return dlBlock(g.title, g.rows); }).join('') : dlView(d, v);
    });
  }

  /* The roles flow in columns: one 1,000-pixel column of short lists was most of the
   * panel. The filter holds element references, so moving its items keeps it working. */
  function wrapRoles(root) {
    var head = root.querySelector('[data-section="cards-by-role"]');
    if (!head) return;
    var n = head.nextElementSibling, nodes = [];
    while (n && n.tagName !== 'H3') {
      if (!n.classList.contains('ctx-filter')) nodes.push(n);
      n = n.nextElementSibling;
    }
    var wrap = document.createElement('div');
    wrap.className = 'ctx-roles';
    var role = null;
    nodes.forEach(function (node) {
      if (node.tagName === 'H4' || !role) {
        role = document.createElement('div');
        role.className = 'ctx-role';
        wrap.appendChild(role);
      }
      role.appendChild(node);
    });
    var after = n || null;
    head.parentNode.insertBefore(wrap, after);
  }

  function wireContext(d) {
    var root = document.getElementById('panel-context');
    if (!root || !window.ContextMD || !d.cards) return;
    var cards = {};
    ((d.cards || {}).cards || []).forEach(function (c) {
      cards[c.name] = { colors: c.colors || [], type_line: c.type_line || '', cmc: c.cmc };
    });
    ContextMD.wireFilters(root, cards);
    wrapRoles(root);
  }

  function rosterPanel(d) {
    var got = rosterFor(d);
    var map = got.map;
    if (!map || !map.cards || !map.regions)
      return absent('associates', sect('associates')[1],
                    sect('associates')[2].replace('The 99', theN(d)), '#8a7fd0', 'map', d);
    var prov = {};
    (got.branch ? got.branch.cards : []).forEach(function (r) { prov[r.name] = r; });
    // The cities, by their trailing index — `map.cards[].city` is that index,
    // not the region id. Looked up per row rather than iterated, now that the
    // list is flat.
    var cityById = {};
    map.regions.filter(function (r) { return r.level === 0; }).forEach(function (r) {
      cityById[parseInt(String(r.id).split('-').pop(), 10)] = r;
    });
    /* ONE FLAT LIST, AND THE CITY IS A LABEL RATHER THAN A CONTAINER.
     *
     * This panel used to render a `<h3>` per city with the members inside a
     * `<details>` fold, to show the deck's SHAPE without spending 3,111 pixels
     * on ninety-nine names. It cost more than it bought. Two things were wrong:
     *
     *  - The preview is an absolutely-positioned `.card-pop` inside the link,
     *    and the list was `columns: 2` — a CSS multi-column box FRAGMENTS its
     *    contents, so a pop that overflowed its column was clipped or split
     *    across the gap. The grid below lays the same two columns out without
     *    fragmenting, which is the actual fix; flattening alone would not have
     *    been one.
     *  - Every card was behind a click. A roster you have to open eight times
     *    to read is a table of contents, not a roster.
     *
     * The city still travels, as a tag on the row: the information the headers
     * carried is kept and the nesting that broke the previews is not. Sorted by
     * name because a flat list is something you look a card UP in.
     */
    var split = !!specOf(d).commanders;
    var rows = map.cards.filter(function (c) { return !split || !c.commander; })
      .slice().sort(function (a, b) { return a.name < b.name ? -1 : 1; });
    var body = '<ul class="rost-list rost-flat">' + rows.map(function (c) {
      var r = cityById[c.city];
      var pair = CITY_INK[(c.city == null ? 0 : c.city) % CITY_INK.length];
      var tag = r
        ? '<span class="rost-tag" style="--city:' + pair[0] + '">' +
          esc(r.label || r.fallback || r.id) + '</span>'
        : '<span class="rost-tag rost-tag-none">unplaced</span>';
      return cardRef(c.name, prov[c.name], tag);
    }).join('') + '</ul>';

    var cmdr = specOf(d).commanders ? map.cards.filter(function (c) { return c.commander; }) : [];
    if (cmdr.length)
      body = '<p class="rost-cmdr">' + cmdr.map(function (c) {
        return cardRef(c.name, prov[c.name]);
      }).join('').replace(/<\/?li[^>]*>/g, '') + '</p>' + body;
    var title = got.branch ? 'The roster — branch ' + esc(got.branch.name) : 'The roster';
    var promise = got.branch
      ? 'Every card in the candidate list, and where it comes from.'
      : 'Every card, with the part of the deck it belongs to. Hover a name for the card.';
    // Title still carries the branch name when one is being viewed; the
    // registry supplies the promise and the tier.
    return panel('associates', title, sect('associates')[2].replace('The 99', theN(d)),
                 sect('associates')[3], '#8a7fd0', body);
  }

  /* ── THE VITALS ────────────────────────────────────────────────────────
   *
   * Strategy-relative by construction: every figure is read against what THIS
   * deck declares, and nothing here ranks it against another deck. That is what
   * makes a grade possible at all — the aggregate refusal in `benchmark.py`
   * stands, because `speed` spans 400x across the fleet and would rank a combo
   * deck last for playing correctly.
   *
   * The fleet band is shown as CONTEXT and never as the verdict.
   */
  // `pct` already exists at the top of this file and handles a non-number. A
  // second `function pct` here would HOIST OVER IT and silently change every
  // other panel's formatting — `node --check` is perfectly happy with two.
  /* Like `facts`, but the VALUE is already HTML — a bold figure and a muted
   * interval. `facts` escapes, correctly, because its twelve other callers pass
   * plain text; widening it would make every one of them a place markup could
   * arrive from data. */
  function vitRows(pairs) {
    var rows = pairs.filter(function (p) { return p[1] != null; })
      .map(function (p) {
        return '<dt>' + esc(p[0]) + '</dt><dd>' + p[1] + '</dd>';
      }).join('');
    return '<div class="facts"><dl>' + rows + '</dl></div>';
  }

  function reading(r) {
    if (!r) return '<span class="ev">—</span>';
    return '<b>' + pct(r.rate) + '</b> <span class="vit-ci">[' +
      pct(r.ci95[0]) + ', ' + pct(r.ci95[1]) + ']</span>';
  }

  function vitalsPanel(d) {
    var v = (d.info || {}).diagnostic;
    // The diagnostic IS the goldfish, read per declared engine — Commander-only.
    if (!v && !specOf(d).commanders) {
      return na('vitals', sect('vitals')[1], sect('vitals')[2], '#4c8fbd', d);
    }
    /* `diagnostic.json` IS NOT A LIFECYCLE STAGE — it is a gated artifact with
     * no `STAGES` row, so `absent()` finds no todo for it and returns ''. That
     * made the vitals tab vanish on NINE OF TEN decks: only ur-dragon has been
     * diagnosed, and the other nine said nothing about the difference between
     * "healthy" and "never measured". Named here instead. */
    if (!v) {
      return noted('vitals', 'Not measured. The seeded diagnostic: engine online by turn, ' +
        'stall risk, and the mana under both.',
        'manamap pilot diagnose ' + ((d.info || {}).slug || '') + ' --write');
    }
    var out = '';
    var e = v.engine || {};
    out += '<h3>Engine</h3>';
    if (!e.available) {
      out += '<p class="ev vit-absent">Not measured — ' + esc(e.why || '') + '</p>';
    } else {
      var rows = ['3', '5', '8'].map(function (t) {
        return ['online by turn ' + t, reading((e.online_by_turn || {})[t])];
      });
      if (e.any_route_by_turn)
        rows.push(['any kill route by 8', reading(e.any_route_by_turn['8'])]);
      out += vitRows(rows);
      if (e.bottleneck)
        out += '<p class="vit-bottleneck"><b>Bottleneck:</b> ' +
          esc(e.bottleneck.label) + ' — ' + reading(e.bottleneck.by_turn_three) +
          ' by turn three</p>';
      out += '<p class="ev">Measured against what this deck DECLARES, and counted ' +
             'over per-iteration assembly — not composed from marginals, which ' +
             'would understate an engine whose components share cards.</p>';
    }
    var s = v.stall || {};
    if (s.two_in_a_row) {
      out += '<h3>Stall</h3>' + vitRows([
        ['two turns in a row with nothing castable', reading(s.two_in_a_row)],
        ['mana-short / hand-empty',
         esc((s.cause || {}).mana_short + ' / ' + (s.cause || {}).hand_empty)],
      ]);
      if (s.fleet) out += '<p class="ev">' + esc(s.fleet) + '</p>';
    }
    var m = v.mana || {};
    if (m.missed_land_drop_by_five) {
      out += '<h3>Mana</h3>' + vitRows([
        ['missed a land drop by turn 5', reading(m.missed_land_drop_by_five)],
        ['mulliganed', reading(m.mulliganed)],
      ]);
      if (m.fleet) out += '<p class="ev">' + esc(m.fleet) + '</p>';
      if (m.correlated) out += '<p class="ev vit-note">' + esc(m.correlated) + '</p>';
    }
    var h = v.harness || {};
    out += '<p class="ev vit-note">' + (h.iterations || '?') +
      ' games, seed ' + (h.seed || '?') + '. No pod and no opponent: this ' +
      'measures a DECK, not a table, and is not a win rate.</p>';
    return panel('vitals', 'The vitals',
                 'Engine online, stall risk and the mana under both.',
                 [], '#4c8fbd', out);
  }

  function briefPanel(d) {
    // From `d.info`, not a second fetch of brief.json: info.json is this page's
    // data model and the composition already carries the brief, so reading the
    // raw file here would be a second source free to disagree with the first.
    var b = (d.info || {}).brief;
    if (!b) return absent('brief', 'The brief', 'What this deck is trying to be.',
                          '#c4a747', 'brief', d);
    // Nothing authored at all (a bare `{slug, format}`) says so once, in the strip.
    if (!b.playstyle && !b.commander_rationale && !b.mana && !b.win_conditions &&
        !(b.design_rules || []).length && !Object.keys(b.targets || {}).length &&
        !(b.notes || []).length && !(b.must_include || []).length &&
        !(b.must_exclude || []).length) return '';
    var out = '';
    if (b.playstyle) out += '<p class="brief-lede">' + esc(b.playstyle) + '</p>';
    if (b.commander_rationale && specOf(d).commanders)
      out += '<h3>Why this commander</h3><p>' + esc(b.commander_rationale) + '</p>';
    if (b.mana) out += '<h3>Mana</h3><p>' + esc(b.mana) + '</p>';
    if (b.win_conditions) out += '<h3>How it wins</h3><p>' + esc(b.win_conditions) + '</p>';
    if ((b.design_rules || []).length)
      out += '<h3>Design rules</h3><ol class="brief-rules">' +
        b.design_rules.map(function (r) { return '<li>' + esc(r) + '</li>'; }).join('') +
        '</ol>';
    var t = b.targets || {}, keys = Object.keys(t);
    if (keys.length) {
      out += '<h3>Targets</h3>' + facts(keys.map(function (k) {
        var v = t[k];
        if (typeof v === 'number' && v > 0 && v < 1) v = pct(v, 1);
        return [k.replace(/_/g, ' '), String(v)];
      }));
    }
    if ((b.must_include || []).length)
      out += '<h3>Must include <span class="ev">' + b.must_include.length + '</span></h3>' +
        list(b.must_include.map(esc), 'brief-in');
    if ((b.must_exclude || []).length)
      out += '<h3>Must exclude <span class="ev">' + b.must_exclude.length + '</span></h3>' +
        list(b.must_exclude.map(esc), 'brief-out');
    if (b.notes) out += '<h3>Notes</h3><p class="ev">' + esc(b.notes) + '</p>';
    out += '<p class="ev brief-caveat">Authored intent, not a measurement. ' + theN(d) +
           ' and the brief may disagree — during a rebuild they will.</p>';
    return panel('brief', 'The brief', 'What this deck is trying to be.', [], '#c4a747', out);
  }

  function bracketPanel(d) {
    var b = d.bracket;
    if (!b && !specOf(d).commanders)
      return na('bracket', 'Bracket', 'The power floor the contents are consistent with.',
        'var(--tier-data)', d, 'the bracket is a Commander construct.');
    if (!b) return absent('bracket', 'Bracket', 'The power floor the contents are consistent with.',
      'var(--tier-data)', 'bracket', d, 'the computed power floor, and what drives it');
    var drivers = (b.drivers || []).map(function (dr) {
      return '<li><b>Forces ' + esc(dr.forces) + '</b> — <span class="chip">' +
        esc(dr.signal) + '</span><span class="ev">' + esc(dr.detail) + '</span></li>';
    }).join('');
    /* THE NAMES, not only the count. A floor driven by "4 Game Changers" is a
     * number you cannot act on; the four cards are what a pilot cuts or keeps.
     * Same pill the card panel pins to a Game Changer's stats line. */
    var gcs = (b.game_changers || []).map(function (n) {
      return '<span class="gc-pill" title="WotC Game Changer">' + esc(n) + '</span>';
    }).join(' ');
    var body =
      '<div style="font-family:var(--display);font-size:2.6em;line-height:1">' +
        esc(b.floor) + ' <span style="font-size:.4em;color:var(--ink-soft)">' +
        esc(b.floor_name || '') + '</span></div>' +
      '<p class="ev">A floor is what the contents are consistent with — never a verdict. ' +
        'Tutor density is reported, never scored.</p>' +
      facts([
        ['Game Changers', (b.game_changers || []).length],
        ['Two-card infinites', (b.two_card_infinites || []).length],
        ['Tutors (reported)', (b.tutors || []).length],
        ['Mass land denial', (b.mass_land_denial || []).length],
        ['Combos contained', b.combo_count]
      ]) +
      (gcs ? '<p class="gc-list">' + gcs + '</p>' : '') +
      (drivers ? '<h3 class="promise" style="margin-top:14px">What drives it</h3>' +
        '<ul class="stack-list">' + drivers + '</ul>' : '');
    return panel('bracket', 'Bracket Floor', 'What table is this deck for?',
                 ['data'], 'var(--stamp-red)', body);
  }

  /* ── DECKCHECK'S THREAT INDEX: a second opinion, dated, never a gate ──
   *
   * `deckcheck.json` (`deckcheck <slug> --write` after the pilot's own scan on
   * DeckCheck). The newest reading, our floor against their bracket, the twelve
   * grades in their five groups, and the omni over the readings of THIS list —
   * labelled ours, because DeckCheck's formula is unpublished. NO PANEL when
   * there is no file: this is opt-in evidence, not a todo, and `absent()` would
   * wrongly offer "measure it now" for a scan only the pilot can run. */
  var DTI_GROUPS = [['R', 'Resources', ['R1', 'R2']], ['A', 'Access', ['A1', 'A2']],
                    ['P', 'Pressure', ['P1', 'P2', 'P3']], ['I', 'Interaction', ['I1', 'I2']],
                    ['S', 'Resilience', ['S1', 'S2', 'S3']]];
  function dtiPanel(d) {
    var doc = d.deckcheck;
    var rs = doc && doc.readings;
    if (!rs || !rs.length) return '';
    var r = rs[rs.length - 1];
    var f = doc.floor_vs_dti || {}, o = doc.omni || {};
    var info = (d.info || {}).deckcheck || {};
    var relation = f.relation ? ({equal: 'agrees with our floor',
      dti_higher: 'above our floor', dti_lower: 'below our floor'})[f.relation] : '';
    var head =
      '<div style="font-family:var(--display);font-size:2.6em;line-height:1">' +
        'B' + esc(r.bracket) + ' <span style="font-size:.4em;color:var(--ink-soft)">' +
        esc(r.score) + '/' + esc(r.max_score) + '</span></div>' +
      '<p class="ev">DeckCheck’s read of the list, ' + esc(r.as_of) +
        (info.stale_list ? ' — <b>describes an older list</b>' : '') +
        (f.floor ? '; our floor is B' + esc(f.floor) + ' (' + esc(relation) + ')' : '') +
        '. Dated external evidence: the floor gates, this never does.</p>' +
      (f.note ? '<p class="ev">' + esc(f.note) + '</p>' : '');
    var grid = '<div class="dti-grid">' + DTI_GROUPS.map(function (g) {
      return '<div class="dti-row"><span class="dti-group">' + esc(g[1]) + '</span>' +
        g[2].map(function (k) {
          return '<span class="chip dti-chip" data-grade="' + esc(r.benchmarks[k]) + '">' +
            esc(k) + ' ' + esc(r.benchmarks[k]) + '</span>';
        }).join('') + '</div>';
    }).join('') + '</div>';
    var omni = o.n
      ? facts([['Omni over ' + o.n + ' reading' + (o.n === 1 ? '' : 's') + ' of this list',
                o.median_score + '/' + r.max_score + ' → B' + o.median_bracket +
                ' (ours, not DeckCheck’s)']])
      : '<p class="ev">' + esc(o.absent_because || 'no reading of this list') + '</p>';
    var link = r.url
      ? '<p><a href="' + esc(r.url) + '" target="_blank" rel="noopener">On DeckCheck ↗</a></p>'
      : '';
    return panel('dti', 'DeckCheck Threat Index', 'What does a second opinion say?',
                 ['data'], 'var(--tier-data)', head + grid + omni + link);
  }

  /* ── KNOWN COMBOS: the Spellbook lines the list contains, and one card short ──
   *
   * `combos.json` is the registry's answer, never the page's: `deck-combos`
   * decides what "inside the list" means (the command zone counts, a line that
   * assumes a different commander is flagged rather than dropped) and ranks
   * the lines; the page draws them in file order. The classes are the card
   * panel's (`comboLineHtml` in mana-map.js) so a line reads the same on both
   * surfaces, with one difference: the card panel is about ONE card and lists
   * its partners, this panel is about the deck and lists every card.
   *
   * The near misses are CAPPED upstream (`summary.near_total` is the uncapped
   * count), so the heading says "showing 50 of 312" rather than letting fifty
   * rows read as the whole answer. The missing card links to the Atlas by the
   * same `?cards=` form the Deck Context uses, with the hover art. */
  function comboCardsHtml(cards, lit) {
    return (cards || []).map(function (n) {
      var on = lit && lit[n];
      return '<span class="combo-partner' + (on ? ' is-missing' : '') +
        '" title="' + esc(n) + '">' + (on ? atlasRef(n) : esc(n)) + '</span>';
    }).join('');
  }

  function atlasRef(name) {
    var url = (window.Shell && Shell.cardImageUrl) ? Shell.cardImageUrl(name, 'normal', deckCards[name]) : null;
    var pop = url ? '<img class="card-pop" data-src="' + esc(url) + '" alt="' + esc(name) + '">' : '';
    return '<a class="cardref" data-card="' + esc(name) + '" href="map.html?cards=' +
      encodeURIComponent(name) + '" tabindex="0">' + esc(name) + pop + '</a>';
  }

  function comboLine(c, kind) {
    var banned = !!c.banned || c.bracket == null;
    var missing = [].concat(c.missing || []);
    var lit = {};
    missing.forEach(function (n) { lit[n] = true; });
    var html = '<div class="combo-line is-' + kind + '" data-id="' + esc(String(c.id)) + '">';
    if (kind === 'near') {
      html += '<span class="combo-tag combo-near">one card short</span>';
    }
    html += comboCardsHtml(c.cards, kind === 'near' ? lit : null);
    if (c.infinite) html += '<span class="inf-badge" title="infinite">∞</span>';
    if (banned) {
      html += '<span class="bracket-pill banned" title="uses a banned card">banned</span>';
    } else {
      html += '<span class="bracket-pill" title="Spellbook bracket ' + esc(String(c.bracket)) +
        '">B' + esc(String(c.bracket)) + '</span>';
    }
    if (c.assumes_other_commander) {
      html += '<span class="combo-note">assumes its own commander</span>';
    }
    if ((c.produces || []).length) {
      html += '<span class="combo-produces">' + esc(c.produces.join(' · ')) + '</span>';
    }
    html += '<a class="combo-link" href="https://commanderspellbook.com/combo/' +
      encodeURIComponent(String(c.id)) + '/" target="_blank" rel="noopener" ' +
      'title="Commander Spellbook">↗</a>';
    return html + '</div>';
  }

  function combosPanel(d) {
    var c = d.combos;
    if (!c) return absent('combos', 'Known combos', 'Every Spellbook line the list contains.',
      'var(--tier-data)', 'combos', d, 'the known lines inside ' + theN(d).toLowerCase() + ', and what is one card short');
    var s = c.summary || {};
    var included = c.included || [], near = c.near || [];
    var out = '';
    var head = included.length + ' known line' + (included.length === 1 ? '' : 's');
    if (included.length) {
      head += ' — ' + (s.infinite || 0) + ' infinite, ' + (s.two_card_infinite || 0) + ' two-card';
    }
    out += '<h3 class="promise combo-head">' + esc(head) + '</h3>';
    if (included.length) {
      out += '<div class="combo-block">' + included.map(function (x) {
        return comboLine(x, 'deck');
      }).join('') + '</div>';
    } else {
      out += '<p class="ev">No known line is inside this list.</p>';
    }
    if (s.excluded_commander_assumption) {
      out += '<p class="ev combo-count">' + esc(s.excluded_commander_assumption) +
        ' line(s) assume a commander this deck does not run, and are counted apart.</p>';
    }
    var total = typeof s.near_total === 'number' ? s.near_total : near.length;
    var nearHead = 'One card short — ' + (near.length < total
      ? 'showing ' + near.length + ' of ' + total
      : total + (total === 1 ? ' line' : ' lines'));
    out += '<h3 class="promise combo-head" style="margin-top:14px">' + esc(nearHead) + '</h3>';
    if (near.length) {
      out += '<div class="combo-block">' + near.map(function (x) {
        return comboLine(x, 'near');
      }).join('') + '</div>';
    } else {
      out += '<p class="ev">Nothing is one card away.</p>';
    }
    var when = (c.combo_data || {}).source_timestamp;
    out += '<p class="ev combo-count">From Commander Spellbook' +
      (when ? ', as of ' + esc(String(when).slice(0, 10)) : '') +
      ((c.combo_data || {}).combo_count ? ' (' + esc(c.combo_data.combo_count.toLocaleString()) +
        ' variants)' : '') +
      '. A line is a Spellbook claim about the cards, not a proof this deck assembles it: ' +
      'the goldfish and The Kill say that.</p>';
    foldNote('combos', included.length + ' line(s) · ' + total + ' one card short');
    return panel('combos', 'Known combos', 'Every Spellbook line the list contains, and one card short.',
                 ['data'], 'var(--tier-data)', out);
  }

  function manaPanel(d) {
    var m = d.mana;
    if (!m) return absent('mana', 'The mana', 'Hypergeometric colour sources.',
      'var(--tier-data)', 'mana', d, 'colour sources and castability, priced against Karsten');
    var L = m.lands || {}, src = (m.sources || {}).lands || {};
    var pAll = (m.on_curve_probability || {}).with_rocks_and_dorks || {};
    var pLand = (m.on_curve_probability || {}).lands_only || {};
    var colours = Object.keys(m.pips || {}).sort();
    var meters = colours.map(function (c) {
      return meter(c + ' on curve (lands + ramp)', pAll[c]);
    }).join('');
    var rows = colours.map(function (c) {
      var sh = (m.shares || {})[c] || {};
      return '<tr><th>' + esc(c) + '</th><td>' + num((m.pips[c] || {}).total_pips, 0) +
        '</td><td>' + esc(src[c] || 0) + '</td><td>' + pct(pLand[c]) + '</td><td>' +
        pct(pAll[c]) + '</td><td>' + pct(sh.pip_share, 0) + ' / ' +
        pct(sh.source_share, 0) + '</td></tr>';
    }).join('');
    var classes = Object.keys(L.classes || {}).map(function (k) {
      return '<span class="chip">' + esc(k) + ' ' + esc(L.classes[k]) + '</span>';
    }).join('');
    var notes = (m.notes || []).map(function (n) {
      return '<li>' + esc(n) + '</li>';
    }).join('');
    var body = meters +
      '<table class="data"><tr><th>Colour</th><th>Pips</th><th>Land sources</th>' +
      '<th>On curve (lands)</th><th>+ ramp</th><th>Pip / source share</th></tr>' +
      rows + '</table>' +
      facts([
        ['Lands', L.total], ['Distinct land cards', L.entries],
        ['Enter tapped', L.enters_tapped],
        ['Rocks', (m.ramp || {})['ramp:rock']], ['Dorks', (m.ramp || {})['ramp:dork']],
        ['Land ramp', (m.ramp || {})['ramp:land']]
      ]) +
      '<div style="margin-top:10px">' + classes + '</div>' +
      (notes ? '<h3 class="promise" style="margin-top:14px">What the audit flags</h3>' +
        '<ul class="stack-list">' + notes + '</ul>' : '') +
      '<div class="assumptions"><b>Hypergeometric draws, not games.</b><ul>' +
        (m.assumptions || []).map(function (a) { return '<li>' + esc(a) + '</li>'; }).join('') +
      '</ul></div>';
    return panel('mana', 'Sources Say', 'Does this mana base keep its promises?',
                 ['data'], 'var(--y2k-blue)', body);
  }

  /* THE MODEL RENDERER. One function for every converted panel.
   *
   * The dossier's four fattest panels were 3,000-4,000px because nothing
   * upstream had an opinion about what mattered, so each rendered its artifact
   * at whatever length it happened to be. `deck_model` now weights every fact
   * headline / body / detail, and this is the only thing that reads that
   * weighting: headline large and inline, body compact, detail behind a
   * disclosure. A panel CANNOT dump its artifact any more, whatever it wants. */
  function factValue(f) {
    var v = f.value;
    if (Array.isArray(v)) {
      return '<ul class="m-list">' + v.map(function (x) {
        return '<li>' + esc(x) + '</li>';
      }).join('') + '</ul>';
    }
    if (v && typeof v === 'object') {
      var ks = Object.keys(v).sort(function (a, b) { return (+a || 0) - (+b || 0); });
      return '<table class="data"><tr>' + ks.map(function (k) {
        return '<th>' + esc(k) + '</th>';
      }).join('') + '</tr><tr>' + ks.map(function (k) {
        return '<td>' + esc(typeof v[k] === 'number' ? num(v[k], 2) : v[k]) + '</td>';
      }).join('') + '</tr></table>';
    }
    return esc(v) + (f.unit && f.unit !== '%' ? ' ' + esc(f.unit)
                     : (f.unit === '%' ? '%' : ''));
  }

  function factLabel(k) {
    return k.indexOf('target:') === 0 ? k.slice(7)
      : k.replace(/_/g, ' ').replace(/^./, function (c) { return c.toUpperCase(); });
  }

  /* A figure and its DEFINITION, together. "Every figure carries its
   * definition, in the report that prints it" — a number a reader has to look
   * up elsewhere gets guessed at, and a mean has been read as a rate here
   * before. The definition is the `title` and the caption, not a footnote. */
  function factRow(k, f, big) {
    if (f.absent_because) {
      return '<p class="m-absent"><b>' + esc(factLabel(k)) + '</b> — not measured: '
        + esc(f.absent_because) + '</p>';
    }
    var ci = f.ci95 ? ' <span class="m-ci">[' + num(f.ci95[0], 3) + ', '
                      + num(f.ci95[1], 3) + ']</span>' : '';
    var n = f.n ? ' <span class="m-n">n=' + esc(f.n) + '</span>' : '';
    if (big) {
      return '<div class="m-head"><span class="m-v">' + factValue(f) + '</span>'
        + ci + n + '<span class="m-k">' + esc(factLabel(k)) + '</span>'
        + '<span class="m-def">' + esc(f.definition) + '</span></div>';
    }
    return '<div class="m-row" title="' + esc(f.definition) + '">'
      + '<span class="m-rk">' + esc(factLabel(k)) + '</span>'
      + '<span class="m-rv">' + factValue(f) + ci + '</span></div>';
  }

  function modelBlock(blk) {
    if (!blk) { return ''; }
    var facts = blk.facts || {};
    var pick = function (w) {
      return Object.keys(facts).filter(function (k) {
        return (facts[k] || {}).weight === w;
      });
    };
    var out = '';
    pick('headline').forEach(function (k) { out += factRow(k, facts[k], true); });
    var body = pick('body');
    if (body.length) {
      out += '<div class="m-body">'
        + body.map(function (k) { return factRow(k, facts[k], false); }).join('')
        + '</div>';
    }
    /* DETAIL IS NEVER INLINE. That is the rule the weight vocabulary exists to
     * enforce, and it is where the assumptions and the per-turn curves live. */
    var detail = pick('detail');
    if (detail.length) {
      out += '<details class="m-detail"><summary>' + detail.length
        + ' more — assumptions, distributions and curves</summary>'
        + detail.map(function (k) {
            return '<div class="m-d"><b>' + esc(factLabel(k)) + '</b>'
              + '<p class="ev">' + esc(facts[k].definition) + '</p>'
              + factValue(facts[k]) + '</div>';
          }).join('')
        + '</details>';
    }
    if (blk.definition) {
      out += '<p class="ev m-scope">' + esc(blk.definition) + '</p>';
    }
    return out;
  }

  function goldfishPanel(d) {
    /* READS THE MODEL, not the artifact. It used to render two meters, every
     * target, a three-by-ten table, a facts list and all 28 model assumptions
     * inline — 3,833 pixels, with nothing marked as mattering more than
     * anything else. */
    var blk = ((d.info || {}).model || {}).goldfish;
    // Before the model block: on a 60-card deck that block is one `absent_because`
    // fact, and the honest panel is the n/a line, not a model with nothing in it.
    if (!specOf(d).commanders)
      return na('goldfish', 'The goldfish', 'Seeded Monte Carlo over resource development.',
        'var(--tier-data)', d);
    if (!blk) return absent('goldfish', 'The goldfish', 'Seeded Monte Carlo over resource development.',
      'var(--tier-data)', 'goldfish', d, 'how fast it develops, over 10,000 seeded games');
    return panel('goldfish', 'By the Numbers', 'What can I expect, turn by turn?',
                 ['data'], 'var(--tier-data)', modelBlock(blk));
  }

  function tenPanel(d) {
    var c = d.considering;
    if (!c) return '';
    var items = (c.ten || []).map(function (e, i) {
      var ev = e.evidence || {};
      var bits = [];
      (ev.combo_lines_opened || []).forEach(function (l) {
        bits.push('◆ completes ' + (l.cards || []).join(' + ') + ' (' + (l.status || '') + ')');
      });
      (ev.obsoletes || []).forEach(function (o) { bits.push('◆ obsoletes ' + o); });
      if ((ev.synergy_partners_in_deck || []).length) {
        bits.push('◆ synergy: ' + ev.synergy_partners_in_deck.join(', '));
      }
      if (ev.edhrec_rank) bits.push('◆ EDHREC rank ' + ev.edhrec_rank.toLocaleString());
      return '<li><span class="rank">' + (i + 1) + '.</span><b>' + esc(e.card) + '</b> ' +
        (e.role ? '<span class="chip">' + esc(e.role) + '</span>' : '') +
        (bits.length ? '<span class="ev">' + esc(bits.join(' · ')) + '</span>' : '') +
        '<span class="ev">★ ' + esc(e.why) + '</span>' +
        (e.natural_cut ? '<span class="ev">Natural cut: ' + esc(e.natural_cut) + '</span>' : '') +
        '</li>';
    }).join('');
    var body = '<p>' + esc(c.assessment) + '</p><ul class="stack-list">' + items + '</ul>';
    return panel('ten', 'The Short List', 'The only ten worth your sleeves.',
                 ['data', 'coach'], 'var(--tier-coach)', body);
  }

  function tutorPanel(d) {
    var t = d.tutors;
    if (!t || !(t.tutors || []).length) return absent('tutors', 'The tutors', 'What to fetch, and when.',
      'var(--tier-coach)', 'tutors', d, 'what each tutor should go and get, by board state');
    var items = t.tutors.map(function (e) {
      var wishes = (e.targets || []).map(function (w) {
        return '<div class="step"><span class="n">→</span><b>' + esc(w.fetch) + '</b>' +
          '<span class="ev">' + esc(w.scenario) + '</span>' +
          '<span class="ev">' + esc(w.why) + '</span></div>';
      }).join('');
      return '<details class="case"><summary>' + esc(e.card) +
        ' <span class="chip">' + (e.targets || []).length + ' wishes</span></summary>' +
        '<div class="body">' + wishes +
        (e.notes ? '<p class="ev">' + esc(e.notes) + '</p>' : '') + '</div></details>';
    }).join('');
    /* THE ASSESSMENT IS ONE UNBROKEN PARAGRAPH — around two thousand characters
     * of coaching, rendered raw, and it was the whole visible bulk of this
     * panel. It is worth reading and it is not what a pilot opens the page for,
     * so the LEAD stays and the rest folds: the same headline/body/detail split
     * `deck_model` makes structural, applied to prose that has no model yet. */
    var lead = '', rest = '';
    var text = String(t.assessment || '');
    var cut = text.indexOf('. ');
    if (cut > 0 && text.length > 260) {
      lead = text.slice(0, cut + 1);
      rest = text.slice(cut + 2);
    } else {
      lead = text;
    }
    var body = '<div class="m-head"><span class="m-v">' + (t.tutors || []).length
      + '</span><span class="m-k">tutor(s)</span>'
      + '<span class="m-def">what each one should go and get, by board state</span></div>'
      + (lead ? '<p>' + esc(lead) + '</p>' : '')
      + (rest ? '<details class="m-detail"><summary>the rest of the read</summary>'
                + '<p>' + esc(rest) + '</p></details>' : '')
      + items;
    foldNote('tutors', (t.tutors || []).length + ' tutor(s)');
    return panel('tutors', 'Fetch Quests', 'One wish per tutor.',
                 ['coach'], 'var(--tier-coach)', body);
  }

  function stacksPanel(d) {
    if (!d.stacks.length) return absent('kill', 'The lines', 'Rules-verified, or not claimed.',
      'var(--tier-verified)', 'stacks', d, 'a board resolved step by step with rules citations — the only fact tier');
    var cases = d.stacks.map(function (s) {
      var steps = ((s.resolution || {}).steps || []).map(function (st) {
        var cites = (st.citations || []).map(function (c) {
          return '<div class="cite"><b>CR ' + esc(c.rule) + '</b> — “' + esc(c.quote) + '”</div>';
        }).join('');
        return '<div class="step"><span class="n">' + esc(st.n) + '</span>' +
          esc(st.action) + '<span class="ev">' + esc(st.effect) + '</span>' + cites + '</div>';
      }).join('');
      var ck = s.checker || {};
      // The pilot notes' argued intro to this line (`manual_prose.combo_lines`,
      // keyed by stack id), ahead of the rules steps it introduces (2026-11-22).
      var intro = paras((((d.prose || {}).combo_lines) || {})[s.id]);
      return '<details class="case"><summary>Case A-' + esc(s.id) + ' · ' + esc(s.title) +
        ' <span class="chip">' + esc(ck.iterations) + ' review cycle(s)</span></summary>' +
        '<div class="body">' +
        (intro.length ? '<div class="line-intro">' + intro.map(function (p) { return leadPara(p, d); }).join('') + '</div>' : '') +
        '<p class="ev">' + esc((s.scenario || {}).question || '') + '</p>' + steps +
        '<p class="ev"><b>Result.</b> ' +
          esc(((s.resolution || {}).final_state || {}).summary || '') + '</p></div></details>';
    }).join('');
    foldNote('kill', d.stacks.length + ' verified line(s)');
    return panel('kill', 'The Kill', 'Every claim, with the rule text behind it.',
                 ['verified'], 'var(--tier-verified)', cases);
  }

  function buildPlanPanel(d) {
    // Only hapatra has one today; the panel appears when the artifact does.
    var p = d.buildPlan;
    if (!p) return '';
    var slots = (p.slots || []).slice(0, 12).map(function (s) {
      var alts = (s.alternates || []).map(function (a) {
        return esc(a.name) + ' (Δ' + num(a.delta, 3) + ')';
      }).join(', ');
      return '<tr><td>' + esc(s.name) + '</td><td>' + esc(s.role || '') + '</td><td>' +
        num(s.score, 3) + '</td><td class="ev">' + alts + '</td></tr>';
    }).join('');
    var body = '<p class="ev">This deck came out of the deterministic builder. Showing the ' +
      'first 12 of ' + (p.slots || []).length + ' scored slots with their runners-up — a ' +
      'small delta means the scorer was nearly indifferent.</p>' +
      '<table class="data"><tr><th>Card</th><th>Role</th><th>Score</th>' +
      '<th>Runners-up</th></tr>' + slots + '</table>';
    return panel('build', 'The Builder\'s Record', 'Why did each slot get filled this way?',
                 ['data'], 'var(--slime-green)', body);
  }


  // ── The constellation ────────────────────────────────────────────────
  //
  // The same `deck_map.json` the magazine renders, drawn the same way and in the
  // SAME COLOURS — `CITY_INK` here is a transcription of `pilot/design.py`'s list,
  // and the two must not drift, or the printed map and the site disagree about
  // which territory is which while both look correct.
  //
  // What the page adds over the printed one is the thing print cannot do: hover a
  // point and the card tells you its name and its city. That was the founder's
  // first requirement for putting the map on the site at all.
  var CITY_INK = [
    ['#E4007C', '#FF66B8'], ['#1B4FD8', '#6E93F5'], ['#3FBF3F', '#8BE28B'],
    ['#C8A03C', '#EBD08A'], ['#7B2D8B', '#B77BC4'], ['#E4002B', '#FF7A93'],
    ['#0FA3A3', '#68DADA']
  ];

  function constellationPanel(d) {
    var map = d.deckMap;
    if (!map || !map.cards || !map.cards.length)
      return absent('map', 'The constellation', "This deck's own layout, in function space.",
        'var(--tier-data)', 'map', d, 'where this deck sits in function space, cut into cities');
    var W = 900, H = 560, PAD = 66;
    var xs = map.cards.map(function (c) { return c.x; });
    var ys = map.cards.map(function (c) { return c.y; });
    var minX = Math.min.apply(null, xs), maxX = Math.max.apply(null, xs);
    var minY = Math.min.apply(null, ys), maxY = Math.max.apply(null, ys);
    var spanX = (maxX - minX) || 1, spanY = (maxY - minY) || 1;
    var k = Math.min((W - 2 * PAD) / spanX, (H - 2 * PAD) / spanY);
    var ox = (W - spanX * k) / 2 - minX * k, oy = (H - spanY * k) / 2 - minY * k;
    var at = function (c) { return [c.x * k + ox, c.y * k + oy]; };
    var ink = function (i, shade) { return CITY_INK[i % CITY_INK.length][shade || 0]; };

    var parts = ['<svg class="deck-constellation" viewBox="0 0 ' + W + ' ' + H + '">',
      '<defs><filter id="dcb" x="-30%" y="-30%" width="160%" height="160%">' +
      '<feGaussianBlur stdDeviation="18"/></filter></defs>',
      '<rect width="' + W + '" height="' + H + '" fill="#0B0A14"/>'];

    // Density: one soft disc per neighbourhood, at its centroid. A hull in SVG
    // that the page also has to hit-test is not worth the code — the disc reads
    // the same at this size and every point stays independently hoverable.
    var lobes = {};
    map.cards.forEach(function (c) {
      var key = c.city + ':' + (c.hood || 0);
      (lobes[key] = lobes[key] || []).push(at(c));
    });
    parts.push('<g filter="url(#dcb)" opacity="0.5">');
    Object.keys(lobes).forEach(function (key) {
      var pts = lobes[key];
      var cx = pts.reduce(function (a, p) { return a + p[0]; }, 0) / pts.length;
      var cy = pts.reduce(function (a, p) { return a + p[1]; }, 0) / pts.length;
      var r = 34 + Math.max.apply(null, pts.map(function (p) {
        return Math.sqrt((p[0] - cx) * (p[0] - cx) + (p[1] - cy) * (p[1] - cy));
      }));
      parts.push('<circle cx="' + cx.toFixed(1) + '" cy="' + cy.toFixed(1) +
                 '" r="' + Math.min(r, 150).toFixed(1) + '" fill="' +
                 ink(+key.split(':')[0]) + '"/>');
    });
    parts.push('</g>');

    (map.edges || []).forEach(function (e) {
      var a = map.cards[e.a], b = map.cards[e.b];
      if (!a || !b) return;
      var pa = at(a), pb = at(b), same = a.city === b.city;
      parts.push('<line x1="' + pa[0].toFixed(1) + '" y1="' + pa[1].toFixed(1) +
        '" x2="' + pb[0].toFixed(1) + '" y2="' + pb[1].toFixed(1) + '" stroke="' +
        (same ? ink(a.city, 1) : '#8A93B5') + '" stroke-opacity="' +
        (same ? 0.36 : 0.2) + '" stroke-width="1"/>');
    });

    map.cards.forEach(function (c) {
      var p = at(c), r = c.commander ? 6 : (c.verified ? 5.5 : 4);
      // <title> is the hover, and it costs nothing: no JS, no tooltip layer, and
      // it survives with scripting off. The city name travels with the card, which
      // is the association the whole page exists to teach.
      var city = (map.regions || []).filter(function (g) {
        return g.level === 0 && g.id === 'city-' + c.city; })[0] || {};
      parts.push('<g class="dc-card"><circle cx="' + p[0].toFixed(1) + '" cy="' +
        p[1].toFixed(1) + '" r="' + r + '" fill="' +
        (c.commander ? '#FFD800' : ink(c.city, 1)) + '"' +
        (c.commander ? ' stroke="#FFD800" stroke-width="2.5" fill-opacity="1"' :
         (c.verified ? ' stroke="#fff" stroke-width="1.5"' : '')) +
        '/><circle class="dc-hit" cx="' + p[0].toFixed(1) + '" cy="' +
        p[1].toFixed(1) + '" r="11" fill="transparent"><title>' + esc(c.name) +
        ' — ' + esc(city.label || city.fallback || '') +
        (c.verified ? ' · in a verified line' : '') + '</title></circle></g>');
    });

    (map.regions || []).filter(function (g) { return g.level === 0; })
      .forEach(function (g) {
        var members = map.cards.filter(function (c) {
          return 'city-' + c.city === g.id; }).map(at);
        if (!members.length) return;
        var cx = members.reduce(function (a, p) { return a + p[0]; }, 0) / members.length;
        var cy = members.reduce(function (a, p) { return a + p[1]; }, 0) / members.length;
        var i = +g.id.split('-').pop();
        parts.push('<text x="' + cx.toFixed(1) + '" y="' + cy.toFixed(1) +
          '" text-anchor="middle" class="dc-label" stroke="#0B0A14" stroke-width="5" ' +
          'paint-order="stroke" fill="' + ink(i, 1) + '">' +
          esc((g.label || g.fallback || '').toUpperCase()) + '</text>');
      });
    parts.push('</svg>');

    var legend = (map.regions || []).filter(function (g) { return g.level === 0; })
      .sort(function (a, b) { return b.count - a.count; })
      .map(function (g) {
        var i = +g.id.split('-').pop();
        return '<li><i style="background:' + ink(i, 1) + '"></i><b>' +
          esc(g.label || g.fallback) + '</b> <span class="ev">' + g.count +
          ' cards' + (g.verified_count ? ' · ✓' + g.verified_count : '') + '</span>' +
          (g.gloss ? '<br><span class="ev">' + esc(g.gloss) + '</span>' : '') + '</li>';
      }).join('');

    /* A VIEW, NOT THE ENGINE (2026-12-09, roadmap 10.4/10.5). The cities are clusters of
     * similar cards, which says where the deck's cards sit, not how it works: the pilot
     * called it a failed concept AS an engine. The engine is the panel above (the path,
     * the computed graph); this stays as a picture, and links to the whole deck on the
     * card map, the one place the two pillars meet. */
    var body = '<p class="ev">A view, not the engine: the deck re-laid-out from its own cards in ' +
      'the 128-dim ability space and clustered, so neighbours are cards that read alike. ' +
      'How the deck actually turns on is the engine\'s path. Hover any point for the card ' +
      'and its city; positions are LOCAL to this deck. ' +
      '<a href="map.html?deck=' + encodeURIComponent(d.slug) + '">See the whole deck on the map →</a></p>' +
      parts.join('') + '<ul class="dc-legend">' + legend + '</ul>';
    return panel('constellation', 'The Constellation',
                 'Where its cards sit (a view, not the engine)', ['data'], 'var(--hot-magenta)', body);
  }


  // ── The workbench half ───────────────────────────────────────────────
  //
  // Everything below reads `info.json` — the shape `deck-info` composes and
  // `deck-info --write` puts on disk. It is deliberately NOT re-derived here: the
  // CLI owns each figure, and a second implementation in the browser is how the
  // deck-builder's scorer drifted from the pipeline's on five of six factors.

  function list(items, cls) {
    return '<ul class="' + (cls || 'wb-list') + '">' +
      items.map(function (i) { return '<li>' + i + '</li>'; }).join('') + '</ul>';
  }

  // A mean without its interval is a number that describes no game. Measured on
  // kianne: arm B's commander damage read mean 17.42 with a median of 0, the whole
  // difference being two games out of twelve.
  function figure(m) {
    if (!m || typeof m.mean !== 'number') return '—';
    var out = String(m.mean);
    if (typeof m.median === 'number' && m.median !== m.mean) out += ' (med ' + m.median + ')';
    if (m.ci95) out += ' ci95 [' + m.ci95[0] + ', ' + m.ci95[1] + ']';
    if (m.n) out += ' n=' + m.n;
    return out;
  }

  function nextPanel(d) {
    var info = d.info;
    if (!info || !info.next || !info.next.length) return '';
    foldNote('next', info.next.length + ' line(s) · ' + esc(String(info.next[0]).slice(0, 70)));
    return panel('next', 'What to do next',
      'Derived from a condition that is true right now.', ['data'],
      'var(--tier-data)',
      list(info.next.map(esc)) +
      '<p class="ev">Every line names the command that would settle it. None of it is ' +
      'judgment about the deck — that is the doctor\'s, behind /prescribe.</p>');
  }


  function statusPanel(d) {
    var info = d.info;
    if (!info || !info.status) return '';
    var st = info.status, b = info.bracket || {};
    var rows = [['Stages complete', st.complete + ' / ' + st.of]];
    if (st.stale && st.stale.length) rows.push(['STALE', st.stale.join(', ')]);
    // Measured under an older simulator (2026-10-21): a state, not a rebuild.
    if (st.older_model && st.older_model.length) {
      rows.push(['OLDER MODEL', st.older_model.join(', ') + ' — the figures were right when taken; `regen --slug` re-reads them when you want']);
    }
    if (st.invalid && st.invalid.length) rows.push(['INVALID', st.invalid.join(', ')]);
    if (st.missing && st.missing.length) rows.push(['Missing', st.missing.join(', ')]);
    if (b.floor) rows.push(['Bracket floor', b.floor + (b.floor_name ? ' (' + b.floor_name + ')' : '')]);
    if (b.target) rows.push(['Target', b.target + (b.within_target ? ' ✓' : ' ✗')]);
    var dc = info.deckcheck;
    if (dc) rows.push(['DeckCheck DTI', dc.score + '/' + dc.max_score + ' → B' + dc.bracket
      + ' (' + dc.as_of + (dc.stale_list ? ', older list' : '') + ')']);
    var r = info.record || {};
    rows.push(['Games logged', r.games || 0]);
    if (r.games) rows.push(['Record', r.win + 'W ' + r.loss + 'L' + (r.draw ? ' ' + r.draw + 'D' : '')]);
    /* AT THE TABLE (2026-10-21): the pilot's own per-game counts, the instrument
     * he trusts where the goldfish is blind. Read off `record.marks`; the page
     * computes nothing. Shown only when a game was marked. */
    var mk = r.marks || {};
    if (r.marks_n) {
      var tbl = [];
      function turn(key, label) {
        var c = mk[key];
        if (!c) return;
        tbl.push(label + ' ' + (c.mean == null ? 'never' : 'T' + c.mean)
          + (c.never ? ' (never in ' + c.never + ')' : '') + ' · n ' + c.n);
      }
      turn('commander_turn', 'first commander');
      turn('both_turn', 'both commanders');
      turn('first_wheel_turn', 'first wheel');
      if (mk.wheel_with_commander_rate != null) {
        tbl.push('first wheel landed on a commander in ' + Math.round(mk.wheel_with_commander_rate * 100) + '%');
      }
      if (mk.kept_hand_passes_rule_rate != null) {
        tbl.push('kept seven passed the keep rule in ' + Math.round(mk.kept_hand_passes_rule_rate * 100) + '%');
      }
      if (mk.commander_removed) tbl.push('a commander removed ' + mk.commander_removed.mean + ' times a game');
      rows.push(['At the table', tbl.join(' · ') + ' (' + r.marks_n + ' marked game' + (r.marks_n === 1 ? '' : 's') + ')']);
    }
    return panel('status', 'Where it stands',
      'Lifecycle, gates and the record.', ['data'], 'var(--tier-data)', facts(rows));
  }

  function auditPanel(d) {
    var a = (d.info || {}).audit;
    if (!a) return '';
    var rows = [];
    if (a.archetype) rows.push(['Archetype', a.archetype]);
    if (a.under && a.under.length) rows.push(['Under', a.under.join(', ')]);
    if (a.over && a.over.length) rows.push(['Over', a.over.join(', ')]);
    var diag = (d.info || {}).diagnosis;
    var body = facts(rows);
    /* THE AXES THE AUDIT DID NOT GRADE, each with its reason — from `audit.json`
     * itself, because `info.audit` carries only the verdicts. On a 60-card deck
     * half the sixteen axes have no cited target (the corpus states them for
     * Commander), and an Under/Over list that silently omitted them would read as
     * "these are fine". */
    var nm = (d.audit || {}).not_measured || {};
    var nmKeys = Object.keys(nm).sort();
    if (nmKeys.length) {
      body += '<h3>Not measured <span class="ev">' + nmKeys.length + '</span></h3>' +
        '<ul class="audit-nm">' + nmKeys.map(function (k) {
          return '<li><b>' + esc(k) + '</b> — <span class="ev">' + esc(nm[k]) + '</span></li>';
        }).join('') + '</ul>';
    }
    if (diag) {
      body += '<p class="ev"><b>Diagnosis</b> (skeptic ' + esc(diag.skeptic) +
        (diag.stale ? ', STALE' : '') + '): ' + esc(diag.verdict || '') + '</p>';
    }
    return panel('audit', 'What limits it',
      'Sixteen cited axes; each target quotes strategy.md.', ['data', 'coach'],
      'var(--tier-coach)', body);
  }

  function enginePanel(d) {
    var e = d.engine;
    if (!e) return absent('engine', 'The engine', 'How the deck actually runs.',
      'var(--tier-coach)', 'engine', d, 'the stages it converts through, and what carries between them');
    var v2 = !!(e._meta && e._meta.v === 2);
    var reading = v2 ? (e.reading || {}) : e;
    var stackIds = function (l) { var v = l.verified_by; return Array.isArray(v) ? v : (v ? [v] : []); };
    var lines = (e.lines || []).map(function (l) {
      var ids = stackIds(l), proved = ids.length > 0;
      var head = v2
        ? esc((l.events || []).join(' › ')) +
          (l.starts > 1 ? ' <span class="ev">' + l.starts + ' starts</span>' : '')
        : esc(l.from) + ' → ' + esc(l.to) + (l.carries ? ' <i>(' + esc(l.carries) + ')</i>' : '');
      var via = v2 && l.via && l.via.length ? ' <span class="ev">' + esc(l.via.join(', ')) + '</span>' : '';
      return '<span class="chip">' + (proved ? '✓' : '·') + '</span> ' + head + via +
        (proved ? ' <span class="ev">stack ' + esc(ids.join(', ')) + '</span>'
                : ' <span class="ev">' + (v2 ? 'computed, no stack' : 'a reading, not a proof') + '</span>');
    });
    var body = '';
    if (reading.thesis) {
      body += '<p class="ev">' + esc(reading.thesis) +
        (reading.stale ? ' <span class="chip cut">written for another list</span>' : '') + '</p>';
    }
    /* THE PATH (roadmap 10.4): how the engine turns on, step by step, with each step's
     * best cards and its redundancy, then what a hand needs to keep. First, because it is
     * what an opening hand is read against; the computed record below is its evidence. */
    if (reading.path && reading.path.length) {
      body += '<p class="ev"><b>How it turns on</b></p><ol class="engine-path">' +
        reading.path.map(function (s) {
          return '<li><b>' + esc(s.step) + '</b><br>' + (s.cards || []).map(function (c) {
              return '<span class="chip">' + esc(c) + '</span>'; }).join(' ') +
            (s.backups && s.backups.length
              ? ' <span class="ev">also ' + s.backups.map(esc).join(', ') + '</span>' : '') +
            '</li>';
        }).join('') + '</ol>';
    }
    if (reading.keep) body += '<p class="ev engine-keep"><b>Keep</b> ' + esc(reading.keep) + '</p>';
    if (!reading.thesis && v2) {
      body += '<p class="ev">No reading yet: the graph below is computed from the cards\' own scripts; ' +
        'the engineer\'s words go under <code>reading</code>.</p>';
    }
    if (v2 && e.components && e.components.length) {
      /* One row per consumed EVENT: who makes it, who reads it, the odds a maker
       * is in the opening seven / by turn three (deck-audit's own hypergeometric). */
      body += '<p class="ev">Components, one per event the deck consumes:</p>' + list(e.components.map(function (c) {
        var od = ((c.activation || {}).producers || {}).odds || {};
        var src = (c.from_opponent ? ' +opponents' : '') + (c.from_turn ? ' +turn' : '');
        return '<b>' + esc(c.event) + '</b> ' + c.redundancy.producers + ' make' + esc(src) +
          ' → ' + c.redundancy.consumers + ' read' +
          (od.by_turn_three != null ? ' <span class="ev">' + Math.round(od.by_turn_three * 100) + '% by T3</span>' : '') +
          (c.thin ? ' <span class="chip cut">thin</span>' : '') +
          (c.modifiers && c.modifiers.length ? ' <span class="ev">× ' + esc(c.modifiers.join(', ')) + '</span>' : '');
      }));
    }
    body += '<p class="ev">Lines' + (v2 ? ', ignition to the terminal' : '') + ':</p>' + list(lines.slice(0, 12));
    if (v2 && e.spof && e.spof.length) {
      body += '<p class="ev">Single points of failure:</p>' + list(e.spof.map(function (s) {
        return '<b>' + esc(s.card) + '</b> <span class="ev">' + esc(s.kind.replace(/_/g, ' ')) +
          (s.event ? ' on ' + esc(s.event) : '') + '</span>';
      }));
    }
    if (v2 && e.coverage) {
      var cv = e.coverage, r = cv.readers || {};
      body += '<p class="ev">Read from Forge\'s scripts: ' + (r.forge || 0) + '; by the goldfish\'s readers: ' +
        (r.goldfish || 0) + '; by nothing: ' + (r.none || 0) + '; partly read: ' + (cv.partial || []).length + '.</p>';
    }
    var cv2 = (reading.critic || {}).verdict;
    if (cv2) body += '<p class="ev">Critic verdict: <b>' + esc(cv2) + '</b></p>';
    return panel('engine', 'The engine',
      v2 ? 'Computed from the cards\' own scripts: what each one consumes and produces, and who feeds whom.'
         : 'Eight stages, and what moves between them.',
      v2 ? ['data', 'verified', 'coach'] : ['verified', 'data', 'coach'],
      v2 ? 'var(--tier-data)' : 'var(--tier-verified)', body);
  }

  function tablePanel(d) {
    var runs = d.sims || [], exps = d.experiments || [];
    // A measurement made against a list the deck no longer holds is still a
    // measurement — of a deck that is gone. `info.json` detects it from the sha
    // every run record stamps, and it says so here rather than letting a precise
    // number pass for a current one.
    var simStale = ((d.info || {}).simulation || {}).stale;
    // The VERSION the run measured, when git knows it — a chip reading
    // `stale · V3` beside a deck at V5 says what `stale` alone could not.
    var simVer = ((d.info || {}).simulation || {}).ran_on_version;
    var expStale = (((d.info || {}).experiments || {}).latest || {}).stale;
    if (!runs.length && !exps.length && !specOf(d).commanders)
      return na('table', 'At the table', 'Forge, seeded, against your own pod.',
        'var(--tier-data)', d);
    if (!runs.length && !exps.length)
      return absent('table', 'At the table', 'Forge, seeded, against your own pod.',
        'var(--tier-data)', 'sim', d);
    
    var body = '';
    runs.forEach(function (run) {
      // A BRANCH SEAT IS FLATTENED FOR FORGE (`@` -> `-`), so looking the seat
      // up by its raw slug finds nothing — the same mistake that printed
      // `wins 0` for a list that had won eleven.
      var seats = (run.analysis || {}).seats || {};
      var me = seats[run.slug] || seats[String(run.slug).replace('@', '-')] || {};
      var rows = [
        ['Table', (run.seats || []).slice(1).map(function (s) { return s.slug; }).join(', ')],
        ['Games', run.games_completed],
        ['Win rate', me.win_rate + (me.win_rate_ci95 ? ' ci95 [' + me.win_rate_ci95.join(', ') + ']' : '')],
        ['Eliminated turn', figure(me.eliminated_turn)],
        ['Combat damage dealt', figure(me.combat_damage_dealt_to_players)]
      ];
      // A WIN RATE NEVER TRAVELS WITHOUT THE PILOTING READING. Forge's AI is
      // untrained and measured at two thirds of a land drop per turn; the number
      // is only readable beside whether OUR seat was handled like the table.
      var pq = ((d.info || {}).simulation || {}).piloting;
      if (pq) {
        rows.push(['AI piloted our seat',
          (pq.comparable ? 'comparably' : 'WORSE than the pod') +
          ' — ' + Math.round(pq.lands_ratio * 100) + '% of the pod\'s land drops']);
      }
      var cd = me.commander_damage;
      if (cd) {
        rows.push(['Cmdr damage on one seat', figure(cd.max_on_one_defender)]);
        rows.push(['Games reaching 21', cd.games_reaching_21 + ' / ' + run.games_completed]);
      }
      body += '<h3 class="slug-line">' + esc(run.run_id.slice(0, 46)) +
        (simStale ? ' <span class="chip stale">stale' +
          (simVer != null ? ' · V' + esc(String(simVer)) : '') + '</span>' : '') + '</h3>' + facts(rows);
    });
    exps.forEach(function (x) {
      var d = x.delta || {}, w = d.win_rate || {}, pw = d.power || {};
      // The interval is on the DIFFERENCE, which is the quantity anyone actually
      // wants and the thing the old artifact could not state — it compared the two
      // arms' marginal intervals and read an overlap as "noise", which is the
      // overlap fallacy. And the minimum detectable difference answers the question
      // a null result raises: could this experiment have found anything at all?
      var band = w.ci95_diff
        ? '[' + w.ci95_diff[0].toFixed(3) + ', ' + w.ci95_diff[1].toFixed(3) + ']'
        : '—';
      var rows = [['A', w.a], ['B', w.b], ['Δ win rate', w.diff],
                  ['Δ 95% interval', band],
                  ['Games per arm', x.games_per_arm]];
      if (pw.minimum_detectable_difference !== undefined &&
          pw.minimum_detectable_difference !== null) {
        rows.push(['Smallest detectable Δ', '±' + pw.minimum_detectable_difference]);
      }
      body += '<h3 class="slug-line">' + esc(x.question || '') +
        (expStale ? ' <span class="chip stale">stale</span>' : '') + '</h3>' + facts(rows) +
        '<p class="ev">' + esc(d.reading || '') + '</p>';
    });
    if (simStale || expStale) {
      body += '<p class="ev"><b>Marked stale:</b> these games were played on a list ' +
        'this deck no longer holds. The figures are true about the deck that played ' +
        'them and say nothing about the current one — re-run <code>simulate</code> ' +
        'or <code>experiment</code> to measure this list.</p>';
    }
    // THE LEDGER: what each decision predicted, and — once the merged list has
    // been played at the same table — what it got. Predicted and realised sit
    // in one row so the instrument's honesty is on the page, not in a commit.
    var dc = (d.info || {}).decisions;
    if (dc && dc.latest && dc.latest.length) {
      var drows = dc.latest.map(function (l) {
        var pr = l.predicted || {}, rl = l.realised;
        var predicted = pr.forge_delta != null
          ? signed(pr.forge_delta) + (pr.forge_ci95 ? ' [' + signed(pr.forge_ci95[0]) + ', ' +
              signed(pr.forge_ci95[1]) + ']' : '') + ' at ' + esc(pr.pod || '')
          : (pr.endpoint ? esc(pr.endpoint) + ' ' + esc(pr.grade || '') : '—');
        var realised = rl
          ? esc(String(rl.wins)) + '/' + esc(String(rl.decided)) + ' = ' + num(rl.rate) +
            (rl.difference ? ' · &Delta; ' + signed(rl.difference.delta) : '') +
            (rl.inside_prediction === true ? ' <span class="chip">inside</span>'
              : rl.inside_prediction === false ? ' <span class="chip stale">outside</span>' : '')
          : (l.kind === 'merge' ? 'awaiting a run of the merged list' : '—');
        return '<tr><td>' + esc(l.id) + '</td><td>' + esc(l.kind) + '</td><td>' +
          esc(l.branch || '') + (l.as_version ? ' <span class="ev">' + esc(l.as_version) + '</span>' : '') +
          '</td><td>' + predicted + '</td><td>' + realised + '</td></tr>';
      }).join('');
      body += '<h3>Decided</h3><p class="ev">' + dc.count + ' line(s) in the ledger' +
        (dc.awaiting_outcome && dc.awaiting_outcome.length
          ? ' · ' + dc.awaiting_outcome.length + ' merge(s) awaiting an outcome' : '') +
        '. Predicted is what the report said when the pilot decided; realised is the ' +
        'merged list\'s own runs at the same table and harness.</p>' +
        '<div class="tablewrap"><table><thead><tr><th>#</th><th>kind</th><th>branch</th>' +
        '<th>predicted</th><th>realised</th></tr></thead><tbody>' + drows + '</tbody></table></div>';
    }
    body += '<p class="ev"><b>Every seat is a Forge AI, including this deck.</b> Forge ' +
      'rates its own AI "poor to ok in control, pretty bad for combo", so a control ' +
      'deck\'s rate is a lower bound and a combo deck\'s is not a measurement. A ' +
      'figure without its interval and its N is not a figure.</p>';
    foldNote('table', runs.length + ' run(s) · ' + exps.length + ' experiment(s)');
    return panel('table', 'At a table',
      'Seeded Forge games against the pilot\'s own pod.', ['data'],
      'var(--tier-data)', body);
  }

  function targetingPanel(d) {
    var doc = d.targeting;
    if (!doc) return '';
    var pol = doc.forge_ai_targeting_policy || {};
    var rows = Object.keys(pol).map(function (k) {
      var h = pol[k];
      return [h.hypothesis,
              (h.rate * 100).toFixed(1) + '% ' +
              'ci95 [' + (h.ci95[0] * 100).toFixed(0) + ', ' + (h.ci95[1] * 100).toFixed(0) + ']' +
              '  vs ' + (h.uniform_expected_rate * 100).toFixed(1) + '% at random' +
              '  p ' + h.permutation_p];
    });
    var body = facts(rows);
    var c = doc.when_the_hypotheses_disagree;
    if (c) {
      // The honest half. The two leading hypotheses agree most of the time, so
      // the headline rate cannot separate them; only the disagreements can.
      body += '<h3 class="slug-line">Where "biggest threat" and "easiest kill" ' +
        'name different seats (' + c.decisions + ' decisions)</h3>' +
        facts(['most_damage_dealt', 'lowest_life', 'neither'].map(function (k) {
          var s = c[k];
          return [k.replace(/_/g, ' '),
                  (s.rate * 100).toFixed(1) + '% ci95 [' +
                  (s.ci95[0] * 100).toFixed(0) + ', ' + (s.ci95[1] * 100).toFixed(0) + ']'];
        })) +
        '<p class="ev">' + esc(c.note) + '</p>';
    }
    body += '<p class="ev"><b>This measures Forge\'s AI, not human politics.</b> ' +
      'There are no deals here, no grudges, no table talk, and no player who ' +
      'remembers what you did last turn. Four fixed decks in four fixed seats, so ' +
      'any policy measured is confounded with deck identity and turn order — it is ' +
      'a statement about this pod, not about Commander.</p>';
    return panel('targeting', 'Who the table attacks',
                 doc.decisions + ' targeting decisions across ' + doc.games +
                 ' simulated games. Opponent modelling, not equilibrium.',
                 ['data'], 'y2k-blue', body);
  }

  function askedPanel(d) {
    var rx = d.prescriptions || [];
    if (!rx.length) return '';
    var items = rx.map(function (p) {
      var answered = p.add_candidates !== undefined && p.add_candidates !== null;
      return '<b>' + esc(p.prompt || p.id) + '</b> — ' +
        (answered ? (p.add_candidates || []).length + ' add(s), ' +
                    (p.cut_candidates || []).length + ' cut(s), skeptic ' +
                    esc((p.skeptic || {}).verdict)
                  : '<i>open — no answer yet</i>');
    });
    return panel('asked', 'Asked and answered',
      'One question to the doctor, scoped and skeptic-checked.', ['data', 'coach'],
      'var(--tier-coach)', list(items));
  }

  /* THE CASE FILE — what a pilot sitting down with this deck needs first.
   *
   * IT DESCRIBES THE CHECKED-IN LIST AND NOTHING ELSE. The dossier once opened
   * by calling ur-dragon a "non-creature treasure engine with an RGW-only mana
   * base" — the design brief of a BRANCH that was measured, found worse and
   * deleted, still sitting in `brief.json` and composed into `info.json` by
   * `deck-info`. The deck it described has 24 creatures, runs two black duals
   * and holds none of the cards the brief named. Explorations belong at the
   * FOOT of this page, behind their own net-change report; the top is the deck
   * you can actually shuffle.
   *
   * STALENESS IS SHOWN, NOT HIDDEN. `deck_status` already computes which
   * artifacts describe an older list — `info.status.stale` — and the page used
   * to render those sections with no mark at all, which is how prose about a
   * different deck reads as current.
   */

  function logPanel(d) {
    var entries = d.log || [];
    /* THE SECTION IS A TAB IN A FILE, so it renders empty rather than vanishing.
     * A file whose tabs disappear when a drawer is empty is the "cleaned up into
     * a narrative" failure this page exists to avoid. */
    if (!entries.length) {
      noted('log', 'Log a game. The debrief agent then routes what it raises to the loop that can settle it.',
            'manamap pilot deck-notes ' + (d.slug || '<slug>') + ' add "…" --result win|loss --opponents 3');
      // TRUE FOR THE DECK'S STAGE: this said "this deck is sleeved" on every deck.
      return section('logs', 'var(--tier-coach)',
        '<p class="ev">No games logged on this deck yet.' + ((d.entry || {}).paper
          ? ' The next one you play lands here, stamped with the exact list you played.' : '') + '</p>');
    }

    var notes = (d.debrief || {}).entries || {};
    var nights = (d.captainsLog || {}).nights || {};
    var wins = 0, losses = 0, undebriefed = 0;
    entries.forEach(function (e) {
      if (e.result === 'win') wins++;
      else if (e.result === 'loss') losses++;
      if (!notes[e.id]) undebriefed++;
    });
    var last = entries[entries.length - 1] || {};
    foldNote('logs', entries.length + ' game(s) · ' + wins + 'W ' + losses + 'L'
      + (undebriefed ? ' · ' + undebriefed + ' not debriefed' : ''));
    var body = '<div class="log-sum">'
      + '<span class="log-n">' + entries.length + '</span> game(s) logged'
      + ' · <b>' + wins + 'W ' + losses + 'L</b>'
      + (last.at ? ' · last ' + esc(last.at.slice(0, 10)) : '')
      + (undebriefed ? ' · <span class="log-todo">' + undebriefed
                       + ' not yet debriefed</span>' : '')
      + '</div>'
      + readBlock((d.captainsLog || {}).read, (d.captainsLog || {}).read_meta);

    /* THE RAW NOTE, ALWAYS REACHABLE. Every entry gets one of these whether or
     * not it has been rendered as a log — a game that exists and is invisible is
     * the one outcome this section forbids. */
    function rawNote(e) {
      var chips = [e.result, (d.causes || {}).entries
                             && ((d.causes.entries[e.id] || {}).cause)]
        .filter(Boolean).map(esc).join(' · ');
      var n = notes[e.id];
      return '<details class="log-raw"><summary>the note as written — '
        + esc((e.at || '').slice(0, 10))
        + (e.opponents ? ', ' + esc(e.opponents) + ' opponents' : '')
        + '</summary>'
        + '<p class="log-raw-text">' + esc(e.text || '') + '</p>'
        + (chips ? '<p class="ev">' + chips + '</p>' : '')
        + (n && n.summary ? '<p class="ev">' + esc(n.summary) + '</p>'
                          : '<p class="ev">not yet debriefed</p>')
        + '</details>';
    }

    /* THE READ — what the games taught, across all of them.
     *
     * This is the part that never existed. Eleven rendered nights across five
     * decks and nothing had ever synthesised ACROSS them: every entry described
     * one evening, and the page could answer "what happened last time" and not
     * "what is this deck, learned from playing it".
     *
     * It renders FIRST because that is the question a pilot opening a dossier
     * is usually asking; the nights are the evidence under it. */
    function readBlock(r, meta) {
      if (!r) { return ''; }
      var out = '<div class="pl-read">';
      var pairs = [['What it does', r.what_it_does],
                   ['How it actually plays', r.how_it_plays]];
      pairs.forEach(function (pair) {
        if (pair[1]) { out += '<h4>' + pair[0] + '</h4><p>' + esc(pair[1]) + '</p>'; }
      });
      // "What to be mindful of" is the Lessons panel in Play it (2026-11-22).
      if ((r.mindful_of || []).length) {
        out += '<p class="ev"><a href="#panel-lessons">' + r.mindful_of.length
          + ' lesson(s) from these games →</a></p>';
      }
      if (r.what_changed) {
        out += '<h4>What changed</h4><p>' + esc(r.what_changed) + '</p>';
      }
      /* WHICH GAMES IT RESTS ON, and how many of them describe the deck as it
       * is now. A read drawn mostly from superseded lists is not wrong — it is
       * about a deck that no longer exists, and the reader has to be able to
       * tell. Same distinction `assessmentPanel` draws for a stale diagnosis. */
      if (meta && (meta.games_considered || []).length) {
        var all = meta.games_considered;
        var cur = all.filter(function (g) { return g.current; }).length;
        out += '<p class="ev">drawn from ' + all.length + ' logged game(s)'
          + (meta.as_of_version ? ', current list V' + esc(meta.as_of_version) : '')
          + ' · ' + cur + ' on the current list'
          + (cur < all.length
              ? ' · <span class="chip stale">' + (all.length - cur)
                + ' on a list this deck no longer runs</span>'
              : '')
          + '</p>';
      }
      return out + '</div>';
    }

    /* One night, plain. It was six sections dictated in a starship captain's
     * register — Situation, Narrative, Assessment, Orders, Coda, under a header
     * quoting a stardate. The pilot could not read the stardate and did not
     * recognise himself in the rest. */
    function block(b) {
      if (!b || !b.summary) { return ''; }
      return '<p class="pl-body">' + esc(b.summary) + '</p>';
    }

    /* Newest night first — "what happened last time" is the question that
     * brought the pilot here. */
    var byId = {};
    entries.forEach(function (e) { byId[e.id] = e; });
    var keys = Object.keys(nights).sort().reverse();
    var placed = {};
    keys.forEach(function (k) {
      (nights[k].source_ids || []).forEach(function (id) { placed[id] = true; });
    });

    /* NEWEST NIGHT OPEN, THE REST FOLDED. Three full logs inline is 4,143px,
     * and "what happened last time" is the question that brought the pilot
     * here — the earlier nights are history and history folds. */
    var rendered = 0;
    keys.forEach(function (k) {
      var night = nights[k] || {};
      var acct = (night.logs || {}).pilot;
      if (!acct) { return; }
      rendered++;
      var older = rendered > 1;
      var pos = night.position_in_evening;
      if (older && rendered === 2) { body += '<details class="pl-older"><summary>earlier nights</summary>'; }
      body += '<article class="pl">'
        + '<p class="pl-head">' + esc(k)
          + (night.version ? ' · ' + esc(night.version) : '')
          + '</p>'
        + block(acct)
        + (pos && pos.of > 1
            ? '<p class="ev">game ' + esc(pos.n) + ' of ' + esc(pos.of)
              + ' that night' + (pos.after ? ', after ' + esc(pos.after) : '')
              + '</p>'
            : '')
        + (night.source_ids || []).map(function (id) {
            return byId[id] ? rawNote(byId[id]) : '';
          }).join('')
        + '</article>';
    });
    if (rendered > 1) { body += '</details>'; }

    /* A GAME WITH NO RENDERED LOG STILL SHOWS. Mirrors "not yet debriefed":
     * the absence is stated, the note is readable, and the command is named. */
    var unrendered = entries.filter(function (e) {
      return !placed[e.id] || !((nights[Object.keys(nights).filter(function (k) {
        return (nights[k].source_ids || []).indexOf(e.id) >= 0;
      })[0]] || {}).logs || {}).pilot;
    });
    if (unrendered.length) {
      body += '<div class="pl-todo"><p class="ev">'
        + unrendered.length + ' night(s) not yet rendered as a log — '
        + '<code>/captains-log ' + esc(d.slug || '') + '</code></p>'
        + unrendered.slice().reverse().map(rawNote).join('') + '</div>';
    }
    return section('logs', 'var(--tier-coach)', body);
  }

  function questionsPanel(d) {
    var qs = (d.info || {}).open_questions || [];
    /* UNRESOLVED LEADS ARE PART OF THE FILE, not a footnote — so "nothing
     * open" is a statement worth making. It also distinguishes a deck nobody
     * has questioned from one whose questions have all been settled, which a
     * vanished section cannot. */
    if (!qs.length) {
      return noted('leads', 'Nothing open. Questions arrive from the engine model, the diagnosis ' +
        'and the debrief; none has raised one against this list.');
    }
    /* TWENTY-ONE QUESTIONS AT FULL LENGTH IS 3,936 PIXELS and answers nothing a
     * reader came for. What they came for is HOW MANY and WHICH LOOP SETTLES
     * THEM — the routes are a closed set, so they count. The questions
     * themselves are evidence and fold. */
    var byRoute = {};
    qs.forEach(function (q) {
      var r = q.settled_by || 'unrouted';
      (byRoute[r] = byRoute[r] || []).push(q);
    });
    var routes = Object.keys(byRoute).sort(function (a, b) {
      return byRoute[b].length - byRoute[a].length;
    });
    var head = '<div class="m-head"><span class="m-v">' + qs.length + '</span>'
      + '<span class="m-k">open lead(s)</span>'
      + '<span class="m-def">every one names the loop that would settle it</span></div>'
      + '<div class="m-body">' + routes.map(function (r) {
          return '<div class="m-row"><span class="m-rk">' + esc(r)
            + '</span><span class="m-rv">' + byRoute[r].length + '</span></div>';
        }).join('') + '</div>';
    var items = qs.map(function (q) {
      return '<span class="chip">' + esc(q.settled_by || '?') + '</span> ' +
        esc(q.question) + '<span class="ev">from ' + esc(q.from) + '</span>';
    });
    foldNote('leads', qs.length + ' open · ' + routes.length + ' route(s)');
    return section('leads', 'var(--tier-coach)', head
      + '<details class="m-detail"><summary>read all ' + qs.length
      + '</summary>' + list(items) + '</details>');
  }

  // ── The handbook on the page (2026-11-22) ────────────────────────────
  //
  // The mulligan, the turns, the emergencies, the table and the log's lessons.
  // `manual_prose.json` (pilot-notes) and `poh_procedures.json` (poh-procedures)
  // were rendered only on the handbook page under manuals/p/, which PRD v2
  // unlinked; the captain's-log read was on this page at screen forty-five.
  // Every block carries the stamp `deck-info` computed for it (info.handbook):
  // which list it was written for, and — for a lesson — which cards it names
  // that the list no longer holds. The page compares nothing; it draws.

  function paras(text) {
    return String(text || '').split(/\n\s*\n/).map(function (p) { return p.trim(); }).filter(Boolean);
  }

  /* The chip that says which list a prose block describes. From `info.handbook`
   * only: `current` is deck-info's comparison, never one made here. */
  function stampChip(d, key) {
    var hb = (d.info || {}).handbook || {}, s = hb[key];
    if (!s) return '';
    if (s.current) return '<span class="chip stamp-ok">written for this list</span>';
    if (!s.written_for) return '<span class="chip stale">no list stamp</span>';
    return '<span class="chip stale">written for ' +
      (s.version ? 'V' + esc(s.version) : esc(s.written_for)) +
      (hb.list_version ? ' · list is V' + esc(hb.list_version) : '') + '</span>';
  }

  /* THE CARDS THAT LEFT, each with the version it last left at. A join of two
   * files the page already holds — `versions.json`'s `out` lists and the
   * `cards.json` names in `deckCards` — so a procedure or a matchup line that
   * names a card no longer in the sleeves can say so where it stands. A card
   * that left and came back is not gone. */
  var goneCache = null;
  function goneCards(d) {
    if (goneCache) return goneCache;
    var inList = {};
    Object.keys(deckCards).forEach(function (n) { inList[n] = 1; inList[n.split(' // ')[0]] = 1; });
    var g = {};
    (((d.versions || {}).versions) || []).forEach(function (v) {
      (v.out || []).forEach(function (n) { if (inList[n]) delete g[n]; else g[n] = v.version; });
    });
    goneCache = g;
    return g;
  }

  /* Escaped text with each departed card marked. Matched on the full name or
   * the part before the comma, whole-word, once per card. */
  function markGone(text, d) {
    var html = esc(text), g = goneCards(d);
    Object.keys(g).forEach(function (name) {
      var short = name.split(',')[0];
      [name, short].some(function (probe) {
        if (probe.length < 5) return false;
        var p = esc(probe).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        var re = new RegExp("(^|[^\\w'])(" + p + ")(?![\\w'])");
        if (!re.test(html)) return false;
        html = html.replace(re, '$1<span class="cut-card">$2<span class="chip cut">left at V' +
          esc(g[name]) + '</span></span>');
        return true;
      });
    });
    return html;
  }

  /* The notes' paragraphs open with a lead in capitals ("KILL ON SIGHT."); the
   * page sets it as the heading it is. */
  function leadPara(p, d) {
    var m = /^([A-Z][A-Z0-9 ,'’\-]{2,}[.:])\s+([\s\S]*)$/.exec(p);
    return m ? '<p><b class="lead">' + esc(m[1]) + '</b> ' + markGone(m[2], d) + '</p>'
             : '<p>' + markGone(p, d) + '</p>';
  }

  function stepList(steps, d, ordered) {
    return '<div class="steps">' + (steps || []).map(function (s, i) {
      return '<div class="step"><span class="n">' + (ordered ? (i + 1) : '→') + '</span>' +
        '<span>' + markGone(s, d) + '</span></div>';
    }).join('') + '</div>';
  }

  function winsPanel(d) {
    var ps = paras((d.prose || {}).how_it_wins);
    var thesis = ((d.info || {}).engine || {}).thesis;
    if (!ps.length && !thesis) {
      return noted('wins', 'No handbook prose yet: how the deck wins, in the notes\' voice.',
        '/write-manual ' + d.slug);
    }
    var keep = ((((d.procedures || {}).normal) || {}).preflight || {}).keep || [];
    var body = ps.length
      ? '<p class="brief-lede">' + markGone(ps[0], d) + '</p>' +
        (ps.length > 1
          ? '<details class="m-detail"><summary>the rest of the argument</summary>' +
            ps.slice(1).map(function (p) { return leadPara(p, d); }).join('') + '</details>'
          : '')
      : '<p class="brief-lede">' + esc(thesis) + '</p>' +
        '<p class="ev">From the engine model; no handbook prose yet.</p>';
    if (keep.length) {
      body += '<p class="keep-line"><b class="lead">Keep.</b> ' + markGone(keep[0], d) +
        ' <a href="#panel-mulligan">the mulligan →</a></p>';
    }
    var chip = stampChip(d, 'prose');
    if (chip) body += '<p class="ev">' + chip + ' pilot notes, how_it_wins</p>';
    return panel('wins', PLAIN.wins, 'How this deck wins, from the pilot notes.',
                 ['coach'], 'var(--tier-coach)', body);
  }

  /* NEW SINCE YOU LAST PLAYED IT (2026-12-09, roadmap Epic 10): the list the last
   * logged game was played on against today's, in copies, and the combo lines the new
   * cards opened. Computed by `refresher` into info.json; the page only draws it. A deck
   * with no game logged shows nothing; a list git never saw says so. */
  function refresherPanel(d) {
    var r = (d.info || {}).refresher;
    if (!r || !r.last_game) return '';
    var promise = 'What is different since game ' + r.last_game + ' on ' + r.last_played + '.';
    var body;
    if (r.absent) {
      body = '<p class="ev">' + esc(r.absent) + '</p>';
    } else if (r.same_list) {
      body = '<p class="brief-lede">The same list you played on ' + esc(r.last_played) +
        '. Nothing in, nothing out.</p>';
    } else {
      // ONE CARD PER LINE, non-lands then lands (the pilot's standing list order).
      var list = function (xs) {
        return xs.length ? '<ul class="refresher-cards">' + xs.map(function (n) {
          return '<li>' + esc(n) + '</li>'; }).join('') + '</ul>' : '<p class="ev">\u2014</p>';
      };
      body = '<div class="mull-cols"><div><h4>In (' + r.in_copies + ')</h4>' + list(r.in || []) +
        '</div><div><h4>Out (' + r.out_copies + ')</h4>' + list(r.out || []) + '</div></div>';
      if ((r.new_lines || []).length) {
        body += '<ul class="refresher-lines">' + r.new_lines.map(function (l) {
          return '<li><b>New line</b> via ' + esc(l['new'].join(', ')) + ': ' +
            esc(l.cards.join(' + ')) +
            (l.produces.length ? ' <span class="ev">(' + esc(l.produces.join(', ')) + ')</span>' : '') +
            '</li>';
        }).join('') + '</ul>';
      }
    }
    return panel('refresher', PLAIN.refresher, promise, ['data'], 'var(--tier-data)', body);
  }

  function mulliganPanel(d) {
    var ps = paras((d.prose || {}).mulligan);
    var pre = (((d.procedures || {}).normal) || {}).preflight || null;
    if (!ps.length && !pre) {
      return noted('mulligan', 'No mulligan written yet: what a keepable hand looks like, and what to ship.',
        '/write-manual ' + d.slug);
    }
    var body = '';
    if (ps.length) {
      body += ps.slice(0, 2).map(function (p) { return leadPara(p, d); }).join('') +
        (ps.length > 2
          ? '<details class="m-detail"><summary>the rest: ramp, colour, what makes a keep</summary>' +
            ps.slice(2).map(function (p) { return leadPara(p, d); }).join('') + '</details>'
          : '');
    }
    if (pre) {
      body += '<div class="mull-cols">' +
        ((pre.keep || []).length ? '<div><h4>Keep</h4>' + stepList(pre.keep, d, false) + '</div>' : '') +
        ((pre.ship || []).length ? '<div><h4>Ship</h4>' + stepList(pre.ship, d, false) + '</div>' : '') +
        '</div>' +
        (pre.note ? '<p class="ev">' + markGone(pre.note, d) + '</p>' : '');
    }
    var chips = [stampChip(d, 'prose'), stampChip(d, 'procedures')].filter(Boolean).join(' ');
    if (chips) body += '<p class="ev">' + chips + ' pilot notes and the pre-flight procedure</p>';
    return panel('mulligan', PLAIN.mulligan, 'What a keepable hand looks like, and what to ship.',
                 ['coach', 'data'], 'var(--tier-coach)', body);
  }

  var PHASES = [['startup', 'Turns one to three'], ['assembly', 'Engine assembly'],
                ['cruise', 'Cruise: the per-turn cycle'], ['closing', 'Closing: lethal, or wait a turn']];

  function proceduresPanel(d) {
    var normal = (d.procedures || {}).normal;
    if (!normal) {
      return noted('procedures', 'No procedures written yet: the turns, as numbered checklists.',
        '/poh-procedures ' + d.slug);
    }
    var cases = PHASES.filter(function (ph) { return ((normal[ph[0]] || {}).steps || []).length; });
    foldNote('procedures', cases.length + ' phase(s)');
    var body = cases.map(function (ph) {
      var steps = normal[ph[0]].steps;
      return '<details class="case"><summary>' + esc(ph[1]) +
        ' <span class="chip">' + steps.length + ' steps</span></summary>' +
        '<div class="body">' + stepList(steps, d, true) + '</div></details>';
    }).join('');
    var chip = stampChip(d, 'procedures');
    return panel('procedures', PLAIN.procedures, 'Pre-flight is the mulligan above; these are the turns.',
                 ['coach'], 'var(--tier-coach)', body + (chip ? '<p class="ev">' + chip + '</p>' : ''));
  }

  function emergenciesPanel(d) {
    var em = (d.procedures || {}).emergency;
    var items = Array.isArray(em) ? em : Object.keys(em || {}).map(function (k) { return em[k]; });
    if (!items.length) {
      return noted('emergencies', 'No emergency procedures yet: one condition per page, what to do.',
        '/poh-procedures ' + d.slug);
    }
    foldNote('emergencies', items.length + ' condition(s)');
    var body = items.map(function (e) {
      var grounded = (e.grounded_in || []).map(function (g) {
        return '<span class="chip">' + esc(g) + '</span>';
      }).join(' ');
      return '<details class="case"><summary>' + esc(e.condition || '') +
        '<span class="ev">' + esc(e.condition_text || '') + '</span></summary>' +
        '<div class="body">' +
        ((e.indications || []).length ? '<h4>How you know</h4>' + stepList(e.indications, d, false) : '') +
        ((e.immediate || []).length ? '<h4>Immediately</h4>' + stepList(e.immediate, d, true) : '') +
        ((e.subsequent || []).length ? '<h4>Then</h4>' + stepList(e.subsequent, d, false) : '') +
        (e.notes ? '<p class="ev">' + markGone(e.notes, d) + '</p>' : '') +
        (grounded ? '<p class="ev">grounded in ' + grounded + '</p>' : '') +
        '</div></details>';
    }).join('');
    var chip = stampChip(d, 'procedures');
    return panel('emergencies', PLAIN.emergencies, 'One condition per fold: how you know, what to do.',
                 ['coach'], 'var(--tier-coach)', body + (chip ? '<p class="ev">' + chip + '</p>' : ''));
  }

  var HANDLING = [['optics', 'How the table reads you'], ['reveal', 'What gives you away'],
                  ['alliances', 'Alliances'], ['targets', 'Who to hit first']];

  function tableReadPanel(d) {
    var threat = paras((d.prose || {}).threat_assessment);
    var match = paras((d.prose || {}).matchups);
    var handling = (d.procedures || {}).handling || null;
    if (!threat.length && !match.length && !handling) {
      return noted('table-read', 'No table read yet: threat optics, the seats, who to hit first.',
        '/write-manual ' + d.slug);
    }
    var seats = match.filter(function (p) { return /^[A-Z][A-Z0-9 ,'’\-]{2,}[.:]\s/.test(p); }).length;
    foldNote('table-read', (seats ? seats + ' seat(s) read' : (threat.length + match.length) + ' paragraph(s)'));
    var body = '';
    if (threat.length) body += '<h4>Threat</h4>' + threat.map(function (p) { return leadPara(p, d); }).join('');
    if (match.length) body += '<h4>Seat by seat</h4>' + match.map(function (p) { return leadPara(p, d); }).join('');
    if (handling) {
      body += HANDLING.map(function (h) {
        var rows = handling[h[0]] || [];
        return rows.length ? '<h4>' + esc(h[1]) + '</h4>' + stepList(rows, d, false) : '';
      }).join('');
    }
    var chips = [stampChip(d, 'prose'), stampChip(d, 'procedures')].filter(Boolean).join(' ');
    if (chips) body += '<p class="ev">' + chips + ' pilot notes and the handling procedure</p>';
    return panel('table-read', PLAIN['table-read'],
                 'Who the table thinks you are, seat by seat, and who to hit first.',
                 ['coach'], 'var(--tier-coach)', body);
  }

  /* THE LESSONS: the captain's-log read's "mindful of" list, one line each,
   * the ones from games on this list first and the older ones folded, every
   * one with its game ids and a mark on any card it names that has left. The
   * Context's own Pilot notes fold underneath. */
  function lessonsPanel(d) {
    var tips = ((d.captainsLog || {}).read || {}).mindful_of || [];
    var hb = ((d.info || {}).handbook || {}).read || {};
    var stamps = hb.tips || [];
    var notes = ctxBody(d, 'pilot-notes');
    if (!tips.length && !notes) {
      return noted('lessons', 'No lessons yet: the captain\'s-log read writes them from the games.',
        '/captains-log ' + d.slug);
    }
    function row(t, i) {
      var s = stamps[i] || {};
      var bits = [];
      if ((s.games || []).length) bits.push('game' + (s.games.length > 1 ? 's ' : ' ') + s.games.join(', '));
      // The departed cards deck-info named are marked inline by `markGone`; the
      // stamp is kept on the row as data for the page's own tests and readers.
      var gone = (s.names_gone || []).map(function (g) { return g.card; }).join('|');
      return '<li class="lesson' + (s.on_current_list ? ' is-current' : '') + '"' +
        (gone ? ' data-names-gone="' + esc(gone) + '"' : '') + '>' + markGone(t, d) +
        (bits.length ? '<span class="ev">' + esc(bits.join(' · ')) + '</span>' : '') +
        '</li>';
    }
    var cur = [], older = [];
    tips.forEach(function (t, i) {
      // No stamps on file (an info.json older than this page): every lesson shows, none folded.
      ((stamps.length && !(stamps[i] || {}).on_current_list) ? older : cur).push(row(t, i));
    });
    var body = (cur.length
        ? '<ul class="lessons">' + cur.join('') + '</ul>'
        : (tips.length ? '<p class="ev">No lesson yet from a game on this list.</p>' : '')) +
      (older.length
        ? '<details class="m-detail"' + (cur.length ? '' : ' open') + '><summary>' + older.length +
          ' from older lists</summary><ul class="lessons">' + older.join('') + '</ul></details>'
        : '') +
      (notes
        ? '<details class="m-detail"><summary>Pilot notes from the Deck Context</summary>' +
          '<div class="ctx-body">' + notes + '</div></details>'
        : '');
    if (tips.length) {
      body += '<p class="ev">' + stampChip(d, 'read') + ' From the captain\'s-log read' +
        (stamps.length ? ': ' + (hb.games_on_this_list || 0) + ' game(s) on this list, ' +
          (hb.games_older || 0) + ' older' : '') +
        '. A lesson that names a card the list no longer holds says so.</p>';
    }
    foldNote('lessons', tips.length + ' lesson(s)' + (stamps.length ? ' · ' + cur.length + ' from this list' : ''));
    return panel('lessons', PLAIN.lessons, 'What the games have taught, in the pilot\'s words, the current list first.',
                 ['coach'], 'var(--tier-coach)', body);
  }

  // ── Assembly ─────────────────────────────────────────────────────────

  // ══ THE COVER SHEET ═══════════════════════════════════════════════════
  //
  // The booking record: who, what state, three numbers, and nothing else. It
  // replaces `caseFilePanel`, which had grown into eight facts, a thesis, a
  // stale list and two absence notices — all useful, none of it something you
  // absorb in thirty seconds, which is the one job a cover sheet has.

  /* WHAT STATE THE FILE IS IN, in one stamped word.
   *
   * The lifecycle and the paper lock are the same question about cardboard
   * asked twice, and `deck_versions.json` already reconciles them — so this
   * reads the reconciled answer rather than re-deciding it. 📌 means SLEEVED
   * and nothing else, the rule the workbench rack lives under. */
  function stampOf(info, entry) {
    var life = info && info.lifecycle;
    if (life) {
      return { word: life.status === 'broken-down' ? 'BROKEN DOWN'
                    : life.status === 'superseded' ? 'SUPERSEDED' : 'RETIRED',
               kind: 'dead', why: life.headline };
    }
    if (entry && entry.paper) {
      var v = entry.paper.release || ('V' + entry.paper.version);
      if (entry.paper.in_sync) {
        return { word: 'SLEEVED ' + v, kind: 'ok', pin: true,
                 why: 'built in paper and level with the repo' };
      }
      return { word: 'SLEEVED ' + v, kind: 'warn', pin: true,
               why: 'the cardboard has drifted from the list' };
    }
    // The rung decides how the list changes, so the page says which one this is.
    if (entry && entry.stage === 'dev') {
      return { word: 'BREWING', kind: 'open', why: 'edited in place; not yet on the bench' };
    }
    return { word: 'ON THE BENCH', kind: 'open',
             why: 'edited in place; nobody has said whether this exists in paper' };
  }

  /* One headline figure. THE DEFINITION TRAVELS WITH IT — a number a reader has
   * to look up elsewhere gets guessed at, and the guesses go one way. */
  function head(label, value, note) {
    return '<div class="cov-num"><div class="cov-k">' + esc(label) + '</div>' +
      '<div class="cov-v">' + (value === null || value === undefined
        ? '<span class="ev">not measured</span>' : esc(value)) + '</div>' +
      (note ? '<div class="cov-note">' + esc(note) + '</div>' : '') + '</div>';
  }

  /* THE STRICTER KEEP RULE, and the label says which.
   *
   * `goldfish.py` reports two and warns about the loose one in its own comment:
   * `keep_first_seven_rate` "sits near 100% inside the keep window for every
   * deck — informative about the mulligan rule, useless as a fitness signal."
   * A cover-sheet number that reads 98% on every deck in the fleet is not a
   * number, so this uses `keep_can_act_by_t3_rate`. */
  function keepRate(d) {
    var oh = ((d.goldfish || {}).metrics || {}).opening_hand || {};
    var r = oh.keep_can_act_by_t3_rate;
    return (r === undefined || r === null) ? null : Math.round(r * 100) + '%';
  }

  /* The newest study on info.json (`deck_info.compose` writes them newest first). */
  function latestStudy(info) {
    var rows = (info && info.studies) || [];
    return rows.length ? rows[0] : null;
  }

  function versionName(v) {
    return (v && v.tags && v.tags.length) ? v.tags[0] : ('V' + (v || {}).version);
  }

  /* The version this deck IS right now.
   *
   * `current_version` is a TOP-LEVEL ordinal on the document, not a flag on the
   * row — a first cut read `v.current`, which is undefined on every row, so
   * every deck resolved to "no version" and the cover sheet reported its record
   * as unmeasured on a deck with three logged games. The fallback is the last
   * row rather than nothing, because a deck with an uncommitted list still has
   * a newest version. */
  function currentVersion(d) {
    var doc = d.versions || {}, vs = doc.versions || [];
    if (!vs.length) return null;
    for (var i = vs.length - 1; i >= 0; i--) {
      if (vs[i].version === doc.current_version) return vs[i];
    }
    return vs[vs.length - 1];
  }

  /* Games played ON one exact list. `versions.json` already carries `record`
   * and `games` per row — `deck_versions.report()` does the join from `log_ids`
   * — so this reads it rather than re-deriving it in the browser. */
  function versionRecord(v) {
    if (!v) return null;
    var r = v.record;
    if (!r) return null;
    var games = v.games !== undefined ? v.games
      : (r.win || 0) + (r.loss || 0) + (r.draw || 0);
    if (!games) return null;
    return { games: games, win: r.win || 0, loss: r.loss || 0 };
  }

  /* ── MOXFIELD: export by paste, a link by hand (docs/viz.md, "Moxfield") ──
   *
   * Moxfield has no API and 403s every server-side request, so nothing here
   * talks to it. "Copy for Moxfield" puts the list on the clipboard in the
   * form its import box takes and opens Moxfield in a new tab for the paste.
   *
   * THE TEXT IS `deck-export <slug> --format moxfield`'S, BYTE FOR BYTE. With a
   * local server the page runs that command through the read-only `cli`
   * endpoint. On the static site it reads the deck's own `decklist.txt` and
   * renders it through `Decklist.parse(…, {printings: true})` + `Decklist.render`,
   * the browser mirror of `check_in.render_decklist`. NOT `cards.json`: that file
   * carries the RESOLVED printing of every row — sharknado's list names no
   * printing at all and its cards.json names a hundred — so exporting it would
   * pin Moxfield to printings the pilot never chose, and disagree with the CLI. */
  var MOXFIELD_NEW = 'https://moxfield.com/decks/personal';

  /* The deck's recorded Moxfield URL, or null. Checked against the host here as
   * well as by `validate-links`: an href is the one place a bad string becomes a
   * live `javascript:` link, and the page should not have to trust a file for it.
   * The pattern MIRRORS `deck_link.SERVICES["moxfield"]["url_re"]`. */
  var LINK_RE = {
    moxfield: /^https:\/\/(www\.)?moxfield\.com\/decks\/[A-Za-z0-9_-]+\/?$/,
    // MIRRORS `deck_link.SERVICES["deckcheck"]["url_re"]` (2026-10-17)
    deckcheck: /^https:\/\/(www\.)?deckcheck\.co\/app\/(decklist|builder)\/[A-Za-z0-9_-]+\/?$/
  };
  function linkUrl(entry, service) {
    var m = entry && entry.links && entry.links[service];
    var url = m && typeof m.url === 'string' ? m.url : null;
    return url && LINK_RE[service] && LINK_RE[service].test(url) ? url : null;
  }
  function moxfieldUrl(entry) { return linkUrl(entry, 'moxfield'); }

  function moxfieldExport() {
    return '<div class="cov-export">' +
      '<button class="todo-cmd" data-act="moxfield-copy"><code>Copy for Moxfield</code>' +
      '<span class="todo-copy moxfield-say"></span></button>' +
      '<p class="ev moxfield-hint">Copies the list and opens Moxfield — paste into ' +
      'Moxfield’s import box.</p></div>';
  }

  /* The export text: the CLI's stdout through the local API, else the static
   * mirror over `decklist.txt`. Rejects with a sentence. */
  function moxfieldText(slug) {
    if (window.Api && Api.ready && Api.has('cli')) {
      return Api.call('cli', { argv: ['deck-export', slug, '--format', 'moxfield'] })
        .then(function (r) {
          if (!r || r.exit) throw new Error((r && r.stdout) || 'deck-export failed');
          return r.stdout;
        });
    }
    return fetch(BASE + encodeURIComponent(slug) + '/decklist.txt', { cache: 'no-cache' })
      .then(function (r) {
        if (!r.ok) throw new Error('no decklist.txt for ' + slug);
        return r.text();
      })
      .then(function (text) {
        if (!window.Decklist) throw new Error('decklist.js did not load');
        var entries = Decklist.parse(text, { printings: true });
        if (!entries.length) throw new Error(slug + ': the decklist parsed to nothing');
        return Decklist.render(entries);
      });
  }

  function wireMoxfield(d) {
    var btn = document.querySelector('[data-act="moxfield-copy"]');
    if (!btn) return;
    var target = moxfieldUrl(d.entry) || MOXFIELD_NEW;
    btn.addEventListener('click', function () {
      if (btn.disabled) return;
      btn.disabled = true;
      var say = btn.querySelector('.moxfield-say');
      moxfieldText(d.slug).then(function (text) {
        var copied = navigator.clipboard && navigator.clipboard.writeText
          ? navigator.clipboard.writeText(text).then(function () { return true; },
                                                     function () { return false; })
          : Promise.resolve(false);
        return copied.then(function (ok) {
          if (say) say.textContent = ok ? 'copied' : 'could not copy — select it below';
          // `noopener`: Moxfield's tab must not get a handle on this page.
          if (ok) { window.open(target, '_blank', 'noopener'); return; }
          // No clipboard (an insecure origin): show the text rather than a
          // button that appears to do nothing.
          var pre = btn.parentElement.querySelector('pre.moxfield-text');
          if (!pre) {
            pre = document.createElement('pre');
            pre.className = 'cmd moxfield-text';
            btn.parentElement.appendChild(pre);
          }
          pre.textContent = text;
        });
      }).catch(function (e) {
        var p = document.createElement('p');
        p.className = 'ev todo-blocked';
        p.textContent = String(e && e.message ? e.message : e);
        btn.parentElement.insertBefore(p, btn.nextSibling);
      }).then(function () { btn.disabled = false; });
    });
  }

  function coverPanel(d) {
    var info = d.info || {}, entry = d.entry || {};
    var g = info.goldfish || {}, rec = info.record || {};
    var stamp = stampOf(info, entry);

    // The manifest entry's `image` is the commander's `art_crop` from cards.json;
    // through `Shell.cardImageUrl` a deck with no row yet still gets art by name.
    var cover = (window.Shell && Shell.cardImageUrl && (entry.image || entry.commander))
      ? Shell.cardImageUrl(entry.commander || '', 'art_crop', entry) : (entry.image || null);
    var art = cover
      ? '<img class="cov-shot" src="' + esc(cover) + '" alt="" loading="lazy">'
      : '<div class="cov-shot cov-shot-none"></div>';

    var marks = [(info.colour_identity || []).join(''),
                 info.size ? info.size + ' cards' : null,
                 info.lands ? info.lands + ' lands' : null]
      .filter(Boolean).join(' · ');
    /* THE PRICE, from `prices.json` only — dated evidence beside the list, quoted
     * with its source and `as_of`. No file, no figure: a cover that printed a
     * live lookup would be the one number on the page with no date on it. */
    var pr = d.prices && typeof d.prices.total_cents === 'number' ? d.prices : null;
    var price = pr
      ? '<dt>Price</dt><dd class="cov-price">≈ $' + esc((pr.total_cents / 100).toFixed(0)) +
        ' <span class="ev">(' + esc(pr.source === 'manapool' ? 'Manapool' : 'Scryfall') +
        ', ' + esc(pr.as_of) + (pr.missing && pr.missing.length
          ? '; ' + esc(pr.missing.length) + ' unpriced' : '') + ')</span></dd>'
      : '';

    var moxUrl = moxfieldUrl(entry);
    var dcUrl = linkUrl(entry, 'deckcheck');
    /* ONE Published line, each site a link, only the sites with a recorded link. */
    var published = [
      moxUrl ? '<a class="cov-moxfield" href="' + esc(moxUrl) +
        '" target="_blank" rel="noopener">Moxfield ↗</a>' : '',
      dcUrl ? '<a class="cov-deckcheck" href="' + esc(dcUrl) +
        '" target="_blank" rel="noopener">DeckCheck ↗</a>' : ''
    ].filter(Boolean).join(' · ');
    var ident = '<div class="cov-id">' +
      '<div class="cov-alias">' + esc(entry.deck_name || info.slug || '') + '</div>' +
      '<div class="cov-sub">' + esc(specOf(d).commanders
        ? (info.commander || []).join(' // ') : specOf(d).name) + '</div>' +
      '<dl class="cov-book">' +
        '<dt>Deck ID</dt><dd>' + esc(info.slug || '') + '</dd>' +
        '<dt>Deck</dt><dd>' + esc(marks) + '</dd>' + price +
        (published ? '<dt>Published</dt><dd>' + published + '</dd>' : '') +
        '<dt>First played</dt><dd>' + (rec.first_played
          ? esc(rec.first_played)
          : '<span class="ev">never played</span>') + '</dd>' +
      '</dl></div>';

    /* THE MO — what this deck is designed to do, in one line. `engine.thesis`
     * is the only sentence in the file that answers it, and when there is none
     * the absence is NAMED: a cover sheet with no MO is a file nobody has
     * opened, which is worth saying out loud rather than leaving blank. */
    var mo = info.engine && info.engine.thesis
      ? '<p class="cov-mo">' + esc(info.engine.thesis) + '</p>'
      : '';
    /* THE BRIEF'S ABSENCE, said here because it is a statement about what the
     * deck is TRYING to be. A brief is the written intent a build starts from;
     * a deck with none is absent rather than empty, and the difference matters
     * during a refactor when the brief and the 99 legitimately disagree. */
    if (!info.brief || !info.brief.playstyle) {
      noted('brief', 'No brief authored for this list. A brief is the written intent a build ' +
        'starts from; this deck has none, which is absent rather than empty.');
    }

    /* THE WORD AND ITS MEASURE, together and never apart. `engine_health` is a
     * VERDICT, which this repo normally refuses to publish — the obsolescence
     * index shipped one over a measure and 36.5% of 22,753 pairs failed a
     * purely mechanical check. It ships here only because the bands are a named
     * constant the pilot can move and the rate rides beside the word. */
    var h = info.engine_health, health = '';
    if (h && h.word) {
      health = '<div class="cov-health is-' + esc(h.word.toLowerCase()) + '"' +
        ' title="' + esc((h.bands || []).map(function (b) {
          return b[1] + ' ≥ ' + Math.round(b[0] * 100) + '%';
        }).join(' · ')) + '">' +
        '<span class="cov-health-w">' + esc(h.word) + '</span>' +
        '<span class="cov-health-y">' + esc(h.why || '') + '</span></div>';
    } else if (h) {
      health = '<div class="cov-health is-none"><span class="cov-health-w">' +
        'ENGINE NOT RATED</span><span class="cov-health-y">' +
        esc(h.why || '') + '</span></div>';
    }

    /* THREE NUMBERS, AND THE RECORD IS THIS VERSION'S — not the lifetime total.
     * A deck that went 0–3 on a list you have since replaced is a fact about a
     * deck that no longer exists, and filing it on the cover sheet under
     * "record" is the most misleading thing this page could do. */
    var cur = currentVersion(d);
    var vrec = versionRecord(cur);
    /* THE BRACKET, where the goldfish head was (2026-11-22). The floor is the
     * gate and the DTI the dated second opinion; no instrument's rate sits on
     * the cover. "Commander by T6" lives with the goldfish, in Instruments. */
    var b = info.bracket || {}, dc = info.deckcheck || {};
    var bracketNote = [b.floor_name ? 'floor: ' + b.floor_name : null,
                       typeof dc.score === 'number'
                         ? 'DTI ' + dc.score + '/' + dc.max_score + ' (' + dc.as_of +
                           (dc.stale_list ? ', older list' : '') + ')' : null]
      .filter(Boolean).join(' · ');
    var nums = '<div class="cov-nums">' +
      (specOf(d).commanders
        ? head('Bracket', b.floor ? 'B' + b.floor : null, bracketNote || 'no bracket report')
        // No commander to cast: the slot says what the deck IS instead.
        : head('Format', specOf(d).name,
               specOf(d).size + (specOf(d).exact ? '' : '+') + ' cards, ' +
               specOf(d).copies + '-of, no commander')) +
      head('Record, ' + (cur ? versionName(cur) : 'this version'),
           vrec ? (vrec.games + ' · ' + vrec.win + '–' + vrec.loss) : null,
           cur ? 'games on this exact list' : 'no version resolved') +
      // THE LATEST STUDY (2026-11-21) takes the goldfish's second slot on the cover:
      // the decision and who made it, not an instrument's rate. Keepable sevens
      // moved to the measurements chapter with the rest of the goldfish.
      head('Latest study',
           latestStudy(info) ? (latestStudy(info).id + ' ' + (latestStudy(info).decision || 'open')) : null,
           latestStudy(info)
             ? ('decided by ' + ((latestStudy(info).decided_by || []).join(', ') || '—') +
                (latestStudy(info).branch ? ' · on ' + latestStudy(info).branch : ''))
             : 'no study yet — a question to Jarvis opens one') +
      '</div>';

    var body = '<div class="cov">' + art +
      '<div class="cov-main">' +
        '<div class="cov-stamp is-' + stamp.kind + '" title="' + esc(stamp.why || '') + '">' +
          (stamp.pin ? '<span class="wb-pin" aria-hidden="true">📌</span>' : '') +
          esc(stamp.word) + '</div>' +
        ident + mo + health + nums +
      '</div></div>';
    return section('cover', 'var(--tier-data)', body);
  }

  // ══ THE RAP SHEET ═════════════════════════════════════════════════════
  //
  // One row per version: what changed, why, what was expected, what happened.
  // ROWS ARE ADDED, NEVER EDITED — that is what makes the file a record rather
  // than a summary, and it is why a row where `observed` contradicts `expected`
  // is the most valuable thing on the page rather than an embarrassment.
  //
  // EVERY COLUMN WAS ALREADY ON THE WIRE. `versions.json` is fetched on every
  // load and carries `in[]` and `out[]` as CARD NAMES, `notes`, `first_date`,
  // `tags` and `log_ids`. The old `recordPanel` rendered `+7 −5` and threw the
  // names away, with a comment admitting it: "the counts are what fits on a
  // row." They fit in a table.

  /* The pilot's own sentence about why a version happened. Authored, in
   * `deck_versions.json`'s tag note — Ur-Dragon's v1.0.1 reads "PATCH: the mana
   * base only… Priced on the goldfish before applying — turn-five land drop
   * 52.5% to 65.1%", which is the WHY and the EXPECTED in one breath. */
  function versionNote(d, v) {
    /* THE NOTE IS ON THE TAG, not on the version row. `deck_versions` keeps
     * versions DERIVED (a git walk) and tags AUTHORED, and the sentence the
     * pilot wrote about why a version happened belongs to the name they gave
     * it — so it is looked up through the tag rather than read off the row,
     * whose own `notes` key is null on every deck in the fleet. */
    var tags = (d.versions || {}).tags || {};
    for (var i = 0; i < (v.tags || []).length; i++) {
      var t = tags[v.tags[i]];
      if (t && t.note) return t.note;
    }
    return '';
  }

  /* IN and OUT, inline and wrapping rather than one name per line.
   *
   * A vertical list looks right on a three-card patch and becomes a wall on a
   * real one — Ur-Dragon's v1.0.2 moved 18 in and 17 out, which is 35 lines in
   * a table cell. Inline, they wrap to the measure and the row stays a row.
   * Cut cards keep their names struck through rather than vanishing: what LEFT
   * is half of what a version IS. */
  var SWATCH_MAX = 14;

  function swatch(names, mark, label) {
    if (!names || !names.length) return '';
    var shown = names.slice(0, SWATCH_MAX);
    var rest = names.length - shown.length;
    return '<div class="rap-side"><span class="rap-side-k">' + esc(label) +
      ' ' + names.length + '</span><ul class="rap-cards">' +
      shown.map(function (c) {
        return '<li class="' + mark + '">' + esc(c) + '</li>';
      }).join('') +
      (rest > 0 ? '<li class="rap-more">+' + rest + ' more</li>' : '') +
      '</ul></div>';
  }

  function rapSheetPanel(d) {
    var vs = ((d.versions || {}).versions) || [];
    if (!vs.length) {
      return section('rap-sheet', 'var(--tier-data)',
        '<p class="ev">No committed versions yet. A version is a commit whose ' +
        'parsed decklist differs from the one before it, so the first one ' +
        'arrives when this list is committed.</p>');
    }
    var cur = currentVersion(d);
    /* WHICH ROW IS SLEEVED. `paper` is a TOP-LEVEL block on the document naming
     * one version, not a flag on the row — 📌 means cardboard and belongs on
     * exactly one line of the rap sheet. */
    var paperV = ((d.versions || {}).paper || {}).version;
    var rows = vs.slice().reverse().map(function (v) {
      var why = versionNote(d, v);
      var rec = versionRecord(v);
      var isNow = cur && v.version === cur.version;
      /* THE HONEST COLUMN. Most versions have no games, and saying so is the
       * point: an untested hypothesis is the normal state of a deck between
       * pod nights, and a table that hid it would read as if every change had
       * been validated. */
      var observed = rec
        ? '<b>' + rec.games + ' game' + (rec.games === 1 ? '' : 's') + '</b> · ' +
          rec.win + '–' + rec.loss
        : '<span class="ev">not played on this list</span>';
      /* THE BASELINE ROW IS NOT A CHANGE. V1 is the first tracked list, so its
       * `in` is the whole deck — 95 names for Ur-Dragon — and listing them
       * reads as a 95-card swap. What the row means is "this is where the
       * numbering starts", and the size says it in four words. */
      var baseline = !(v.out || []).length && (v['in'] || []).length > 40;
      return '<tr' + (isNow ? ' class="rap-now"' : '') + '>' +
        '<th scope="row">' + esc(versionName(v)) +
          (isNow ? ' <span class="chip">current</span>' : '') +
          (paperV === v.version
            ? ' <span class="wb-pin" aria-hidden="true">📌</span>' : '') +
        '</th>' +
        '<td class="rap-when">' + esc(v.first_date || '') + '</td>' +
        '<td class="rap-diff">' +
          (baseline
            ? '<span class="ev">the first tracked list — ' +
              (v.size || (v['in'] || []).length) + ' cards, where the ' +
              'numbering starts</span>'
            : swatch(v['in'], 'rap-in', 'in') + swatch(v.out, 'rap-out', 'out') ||
              '<span class="ev">no card moved</span>') +
        '</td>' +
        '<td class="rap-why">' + (why ? esc(why)
          : '<span class="ev">no note — <code>deck-version ' +
            esc((d.info || {}).slug || '') + ' tag</code> records why</span>') +
        '</td>' +
        '<td class="rap-obs">' + observed + '</td></tr>';
    }).join('');

    foldNote('rap-sheet', vs.length + ' version(s)');
    return section('rap-sheet', 'var(--tier-data)',
      '<div class="rap-wrap"><table class="rap">' +
      '<thead><tr><th scope="col">Version</th><th scope="col">Date</th>' +
      '<th scope="col">What changed</th><th scope="col">Why, and what was expected</th>' +
      '<th scope="col">Observed</th></tr></thead><tbody>' + rows + '</tbody></table></div>' +
      '<p class="ev rap-foot">Rows are added, never edited. Where <b>observed</b> ' +
      'contradicts what was expected, that disagreement is the record — it is ' +
      'not corrected here.</p>');
  }

  // ══ PRIORS ════════════════════════════════════════════════════════════
  //
  // Every game, one row, with how it ended. The log has held `opponents` and
  // `tags` since it shipped and the page rendered neither; `result` was only
  // ever shown as a running total. A game is a record.

  var CAUSE_GLOSS = {
    'mana-drought': 'colour or land screw',
    'removal': 'picked apart one card at a time',
    'wipe': 'a board wipe, and no rebuild',
    'combo': 'an opponent comboed off',
    'politics': 'the table converged',
    'raced': 'someone was simply faster',
    'stalled': 'the engine never assembled',
    'won': 'the deck closed the game'
  };

  /* Which version was on the table. The log stamps `decklist_sha256`; the
   * version list carries every byte-sha that maps to each version. That join is
   * the whole reason the log carries a sha at all. */
  function versionOfSha(d, sha) {
    var vs = ((d.versions || {}).versions) || [];
    for (var i = 0; i < vs.length; i++) {
      var m = vs[i].decklist_sha256s || [];
      if (m.indexOf(sha) >= 0 || vs[i].decklist_sha256 === sha) return vs[i];
    }
    return null;
  }

  function priorsPanel(d) {
    var log = d.log || [];
    if (!log.length) {
      return '';   // The game notes panel beside it states this once.
    }
    var causes = ((d.causes || {}).entries) || {};
    var rows = log.slice().reverse().map(function (e) {
      var v = versionOfSha(d, e.decklist_sha256);
      var c = causes[e.id];
      return '<tr>' +
        '<th scope="row">' + esc(e.at ? e.at.slice(0, 10) : '') + '</th>' +
        '<td>' + (e.opponents ? esc(e.opponents + 1) + '-player' :
                  '<span class="ev">—</span>') + '</td>' +
        '<td>' + (v ? esc(versionName(v)) :
                  '<span class="ev">unmatched list</span>') + '</td>' +
        '<td class="pri-' + esc(e.result || 'none') + '">' +
          esc((e.result || '—').toUpperCase()) + '</td>' +
        '<td>' + (c
          ? '<span class="pri-cause" title="' + esc(c.note || '') + '">' +
            esc(c.cause) + '</span> <span class="ev">' +
            esc(CAUSE_GLOSS[c.cause] || '') + '</span>'
          : '<span class="ev">no cause filed</span>') + '</td></tr>';
    }).join('');

    /* THE ROLL-UP IS THE POINT OF CODING THE CAUSE. Three losses to `removal`
     * and three to `mana-drought` are two different decks with the same record,
     * and prose cannot be counted. Composed by `deck-info`, not here, so the
     * rows and the totals cannot disagree about the vocabulary. */
    var counts = ((d.info || {}).record || {}).cause_counts || {};
    var keys = Object.keys(counts);
    var roll = keys.length
      ? '<p class="pri-roll">' + keys.sort(function (a, b) {
          return counts[b] - counts[a] || (a < b ? -1 : 1);
        }).map(function (k) {
          return '<span class="chip">' + esc(k) + ' ×' + counts[k] + '</span>';
        }).join(' ') + '</p>'
      : '';

    return section('priors', 'var(--tier-coach)',
      '<div class="rap-wrap"><table class="rap pri">' +
      '<thead><tr><th scope="col">Date</th><th scope="col">Pod</th>' +
      '<th scope="col">Version</th><th scope="col">Result</th>' +
      '<th scope="col">How it ended</th></tr></thead><tbody>' + rows +
      '</tbody></table></div>' + roll +
      '<p class="ev">The cause is the pilot’s own claim about their own game, ' +
      'from a closed vocabulary so the counts above mean something. Nothing ' +
      'derives it.</p>');
  }

  // ══ THE ANALYST'S ASSESSMENT ══════════════════════════════════════════
  //
  // LAST, AND SEPARATE. A dossier where the analyst's opinion is mixed into the
  // record loses trust — and that is exactly what the old page did, rendering
  // the diagnosis verdict as one inline sentence inside the audit panel, three
  // lines under a measured figure and in the same typeface.

  function assessmentPanel(d) {
    var dg = (d.info || {}).diagnosis;
    if (!dg) {
      /* NO READ IS ITSELF A FACT ABOUT THE FILE, and the last section is where
       * a reader looks for one. `absent()` returns '' when the stage is not in
       * the deck's todo list — right for a reference panel, wrong for a tab. */
      return noted('assessment', 'Nobody has read this deck yet. An assessment is what someone thinks of it.',
        '/diagnose-deck ' + ((d.info || {}).slug || ''));
    }
    var cur = currentVersion(d);
    var head = '<div class="as-head">' +
      '<span class="as-verdict">' + esc(dg.verdict || 'no verdict stated') + '</span>' +
      '</div>';
    var meta = '<dl class="facts">' +
      '<dt>Read against</dt><dd>' + (dg.stale
        ? '<span class="chip stale">a list this deck no longer runs</span>'
        : esc(cur ? versionName(cur) : 'the current list')) + '</dd>' +
      '<dt>Skeptic</dt><dd>' + esc(dg.skeptic || 'not run') + '</dd>' +
      '</dl>';
    /* STALE IS NOT WRONG. The read was true about the list it was made against;
     * it just does not describe this one. Saying "superseded" rather than
     * greying it out is the difference between a file and a dashboard. */
    var note = dg.stale
      ? '<p class="as-stale">Superseded by a later list. Kept as written — it ' +
        'was true of the deck it was read against. <code>/diagnose-deck ' +
        esc((d.info || {}).slug || '') + '</code> for a current read.</p>'
      : '';
    return section('assessment', 'var(--tier-coach)', head + meta + note);
  }

  /* The deck on screen, for the page-state beacon: `?deck=` may be absent (the page
   * then shows the manifest's first deck), so the URL alone cannot answer it. */
  var shownSlug = null;

  function render(slug, d) {
    d.slug = slug;
    shownSlug = slug;
    var issue = d.issue || {};
    document.title = (issue.deck_name || slug) + ' — Deck Dossier';
    document.getElementById('deckName').textContent = issue.deck_name || slug;
    // The commander and the version — NOT "Pilot's Manual Vol. 006". Volume
    // numbers belong to the magazine this surface replaced, and the version is
    // both truer and more useful: it is the list the games attach to.
    // `info.json` deliberately omits the version — it is a git walk, and a
    // committed copy is one commit behind forever. The manifest's `paper` block
    // carries the SLEEVED version, which is the more useful fact anyway: it is
    // the list the games attach to.
    var paper = (d.entry || {}).paper;
    document.getElementById('commanderLine').textContent =
      (issue.commander || (specOf(d).commanders ? '' : specOf(d).name)) +
      (paper ? ' \u00b7 sleeved V' + paper.version : '');
    // A deck is loadable here as soon as it has a cards.json; a magazine issue is a
    // separate, later, expensive step. Linking to `../manuals/<slug>.html`
    // unconditionally sent every unpublished deck to a 404 — the manifest carries
    // `published` precisely so this link can tell the two apart.
    // A deck that no longer exists as cardboard says so, rather than inviting
    // someone to sleeve it. The flag rides in the manifest.
    var life = (d.info || {}).lifecycle;
    if (life) {
      var head = document.querySelector('.dossier-head');
      var flag = document.createElement('div');
      flag.className = 'slug-line';
      flag.style.cssText = 'color:var(--tier-coach);margin-top:6px';
      flag.textContent = '⚑ ' + life.headline + ' — ' + life.body;
      head.firstElementChild.appendChild(flag);
    }

    // No magazine link. The surfaces are the workbench, the map, the dossier and
    // the Pilot's Manual — the magazine is not a product any more, so pointing a
    // pilot at it is offering them a page nobody maintains. The RENDERER is not
    // deleted and the issues stay on disk: they are the record of what was
    // published, and `issue.json` still carries the deck's `status`, which
    // `deck_lifecycle` reads. What goes is the invitation, not the archive.
    var link = document.getElementById('issueLink');
    if (link) link.remove();
    // NO PILOT'S MANUAL LINK (PRD v2 Step 3, 2026-10-07). The Deck Context now
    // leads this page and replaces the handbook as the thing a pilot reads; the
    // pages under manuals/p/ stay on disk until Step 6's deletions, unlinked.
    // The map's Deck Lens reads ?deck=<slug> on entry, so this deep-links straight
    // into the overlay rather than dropping the reader on an unfiltered map.
    document.getElementById('lensLink').href = 'map.html?deck=' + encodeURIComponent(slug);

    /* EIGHT CHAPTERS, one scrollable page, and a chapter with nothing in it is not
     * drawn: its absences are in the strip at the foot, which is built LAST because
     * every panel above reports to it. Panels keep their `#panel-<id>`. */
    missing = [];
    FOLD_NOTES = {};
    goneCache = null;
    d.ctxParts = contextParts(d);
    d.ctxChangelog = (d.ctxParts && d.ctxParts.by['context-changelog'])
      ? d.ctxParts.by['context-changelog'].body : '';
    // Branches stay open while one is in flight; decided ones fold.
    var inFlight = ((d.info || {}).branches || []).some(function (x) { return !x.unreadable && !branchDecided(x); });
    FOLDS.branches = inFlight ? 'open' : 'closed';
    var content = {
      brief: [coverPanel(d), summaryPanel(d), winsPanel(d), nextPanel(d)],
      play: [refresherPanel(d), mulliganPanel(d), lessonsPanel(d), proceduresPanel(d), emergenciesPanel(d),
             tableReadPanel(d), tutorPanel(d)],
      cards: [editPanel(d), decklistPanel(d), contextPanel(d), combosPanel(d), stacksPanel(d),
              rosterPanel(d), constellationPanel(d), artPanel(d)],
      record: [priorsPanel(d), branchPanel(d), logPanel(d),
               ctxPart(d, 'history', 'change-history', 'What changed in the deck, by the Context Keeper.', ['coach']),
               rapSheetPanel(d),
               ctxPart(d, 'studies-ctx', 'studies', 'The studies, as the Deck Context lists them.', ['coach']),
               ctxPart(d, 'questions', 'open-questions', 'Questions only games or tests can settle.', ['coach']),
               questionsPanel(d), briefPanel(d), askedPanel(d), tenPanel(d), buildPlanPanel(d),
               assessmentPanel(d)],
      instruments: [manaPanel(d), auditPanel(d), vitalsPanel(d), goldfishPanel(d), tablePanel(d),
                    targetingPanel(d), bracketPanel(d), dtiPanel(d), enginePanel(d),
                    ctxPart(d, 'numbers', 'numbers', 'Generated figures from the Deck Context.', ['data'])]
    };
    var coverage = coveragePanel(d);
    var chapters = DOSSIER.map(function (c) {
      var body = content[c[0]].filter(Boolean).join('');
      return body ? { id: c[0], title: c[1], promise: c[2], body: body } : null;
    }).filter(Boolean);
    var nav = '<nav class="dossier-nav" aria-label="Sections of this page">' + chapters.map(function (c) {
      return '<a href="#ch-' + c.id + '" data-ch="ch-' + c.id + '">' + esc(c.title) + '</a>';
    }).join('') + (coverage ? '<a href="#ch-coverage" data-ch="ch-coverage">Not yet</a>' : '') + '</nav>';
    var html = nav + chapters.map(function (c) {
      return '<div class="chapter" id="ch-' + c.id + '"><h2 class="chapter-title">' + esc(c.title) +
        '</h2><p class="chapter-promise">' + esc(c.promise) + '</p><div class="panels">' + c.body + '</div></div>';
    }).join('') + (coverage ? '<div class="chapter" id="ch-coverage"><div class="panels">' + coverage + '</div></div>' : '');
    document.getElementById('panels').innerHTML = html;
    // THE DEEP LINK LANDS (2026-10-20): the workbench links `#panel-branches`
    // and the panels did not exist when the browser tried to jump. A folded
    // panel opens first (2026-11-22), on load and on every in-page jump.
    openHash();
    if (window.scrollToHash) window.scrollToHash();
    if (!render.hashWired) {
      render.hashWired = true;
      window.addEventListener('hashchange', openHash);
    }
    wireContext(d);
    wireDecklist(d);
    wireMoxfield(d);
    wireArt(d);
    wireEdit(d);
    wireNav();
    var bits = [d.stacks.length + ' verified line(s)'];
    if ((d.sims || []).length) bits.push(d.sims.length + ' sim run(s)');
    if ((d.experiments || []).length) bits.push(d.experiments.length + ' experiment(s)');
    if (!d.info) bits.push('no info.json — run `deck-info ' + slug + ' --write`');
    document.getElementById('status').textContent =
      bits.join(' · ') + ' · artifacts read from data/decks/' + slug + '/';
  }

  /* ── The art ──────────────────────────────────────────────────────────────
   *
   * Every line of the list as the card it is: the art, the artist, foil, and
   * whether the pilot chose it or it is merely what Scryfall showed. Viewing is
   * static. Choosing writes, so it is local: with no server the tiles are not
   * buttons and the tools below are gone (`Api.has`). The rows come from THE LIST
   * (a split card has one tile per art) and the art from `cards.json`.
   */
  function artKey(name) { return String(name || '').split(' // ')[0].toLowerCase(); }

  function artRows(d) {
    if (!window.Decklist || !d.listText) return [];
    var byName = {};
    (((d.cards || {}).cards || []).concat((d.cards || {}).sideboard || [])).forEach(function (c) {
      byName[artKey(c.name)] = c;
    });
    return Decklist.parse(d.listText, { printings: true }).map(function (e) {
      var card = byName[artKey(e.name)] || {};
      var arts = card.printings || [];
      var art = arts.filter(function (a) {
        return e.set && a.set === e.set && String(a.collector_number) === String(e.collector_number);
      })[0] || card;
      return { name: e.name, quantity: e.quantity, pinned: !!e.set, foil: !!e.foil,
               set: e.set || card.set || '', collector_number: e.collector_number || card.collector_number || '',
               artist: art.artist || '', image: art.image || '',
               land: /\bLand\b/.test(card.type_line || ''),
               // "Basic lands are basic lands": a loose one is any basic, not a gap.
               anyBasic: !e.set && /^Basic\b/.test(card.type_line || '') };
    }).sort(function (a, b) {
      return (a.land - b.land) || a.name.toLowerCase().localeCompare(b.name.toLowerCase()) ||
        String(a.collector_number).localeCompare(String(b.collector_number));
    });
  }

  function artTile(r, i, canPick) {
    var tag = canPick ? 'button' : 'div';
    var where = r.anyBasic ? 'any printing'
      : r.set ? '(' + String(r.set).toUpperCase() + ') ' + r.collector_number : 'no printing';
    return '<' + tag + (canPick ? ' type="button"' : '') + ' class="art-tile' + (canPick ? ' can-pick' : '') +
        (r.pinned || r.anyBasic ? '' : ' is-loose') + '" data-art="' + i + '"' +
        (r.pinned || r.anyBasic ? '' : ' data-loose="1"') + '>' +
      (r.image ? '<img src="' + esc(r.image) + '" alt="' + esc(r.name) + '" loading="lazy">' : '<img alt="' + esc(r.name) + '">') +
      '<span class="art-name">' + esc(r.quantity + ' ' + r.name) + '</span>' +
      '<span class="art-meta">' + esc(where) + (r.foil ? ' \u00b7 foil' : '') + '</span>' +
      (r.artist ? '<span class="art-meta">' + esc(r.artist) + '</span>' : '') +
      (r.pinned || r.anyBasic ? '' : '<span class="art-mark">not pinned</span>') +
      '</' + tag + '>';
  }

  function artBody(d) {
    var rows = artRows(d);
    var canPick = !!(window.Api && Api.has && Api.has('art/set') && window.Printings);
    var counted = rows.filter(function (r) { return !r.anyBasic; });
    var loose = counted.filter(function (r) { return !r.pinned; }).length;
    var grid = function (land) {
      var part = rows.map(function (r, i) { return [r, i]; }).filter(function (x) { return x[0].land === land; });
      return part.length
        ? '<div class="art-heading">' + (land ? 'Lands' : 'Non-lands') + '</div><div class="art-grid">' +
          part.map(function (x) { return artTile(x[0], x[1], canPick); }).join('') + '</div>'
        : '';
    };
    return '<div class="art-tools">' +
        '<span class="art-count">' + (counted.length - loose) + ' of ' + counted.length + ' lines pinned' +
          (rows.length > counted.length ? ', basics any printing' : '') + '</span>' +
        (loose ? '<label><input type="checkbox" data-act="art-loose"> only not pinned</label>' : '') +
        (canPick && loose ? '<button type="button" data-act="art-pin">Pin everything shown</button>' : '') +
        (canPick ? '<button type="button" data-act="art-undo" hidden>Undo</button>' : '') +
        '<button type="button" data-act="art-copy">Copy for Mana Pool</button>' +
        '<div class="art-say" role="status"></div>' +
      '</div>' +
      '<div data-art-grids>' + grid(false) + grid(true) + '</div>';
  }

  function artPanel(d) {
    if (!d.listText || !d.cards) return '';
    var counted = artRows(d).filter(function (r) { return !r.anyBasic; });
    foldNote('art', counted.filter(function (r) { return r.pinned; }).length + ' of ' + counted.length + ' pinned');
    return panel('art', 'The art', 'Which physical card each line is. An order buys what is pinned here; ' +
      'a card that is not pinned lets the shop choose.', ['data'], 'var(--tier-data, #888)',
      '<div data-art-body>' + artBody(d) + '</div>');
  }

  /* The paste. With a server it is the `order` command's; the static site writes the
   * same lines from the list, because a shop paste should not need a server. */
  function artPaste(d) {
    if (window.Api && Api.has && Api.has('order')) {
      return Api.call('order', { slugs: [d.slug], check: true });
    }
    var merged = {};
    artRows(d).forEach(function (r) {
      var line = r.name + (r.pinned ? ' (' + String(r.set).toUpperCase() + ') ' + r.collector_number : '') +
        (r.foil ? ' *F*' : '');
      merged[line] = (merged[line] || 0) + r.quantity;
    });
    var seen = {}, lines = [];
    artRows(d).forEach(function (r) {
      var line = r.name + (r.pinned ? ' (' + String(r.set).toUpperCase() + ') ' + r.collector_number : '') +
        (r.foil ? ' *F*' : '');
      if (!seen[line]) { seen[line] = 1; lines.push(merged[line] + ' ' + line); }
    });
    return Promise.resolve({ text: lines.join('\n') + '\n', check: null });
  }

  function artPoll(id) {
    return new Promise(function (resolve, reject) {
      (function tick() {
        Api.call('job', { id: id }).then(function (row) {
          if (row.state === 'running') { setTimeout(tick, 700); return; }
          if (row.state === 'done') { resolve(row.result); return; }
          reject(new Error(row.error || 'the job failed'));
        }).catch(reject);
      })();
    });
  }

  function wireArt(d) {
    var host = document.querySelector('[data-art-body]');
    if (!host) return;
    var say = function (t) { var el = host.querySelector('.art-say'); if (el) el.textContent = t; };
    var reread = function () {
      return Promise.all([
        fetch(BASE + d.slug + '/decklist.txt', { cache: 'no-store' }).then(function (r) { return r.text(); }),
        fetch(BASE + d.slug + '/cards.json', { cache: 'no-store' }).then(function (r) { return r.json(); })
      ]).then(function (got) {
        d.listText = got[0];
        d.cards = got[1];
        deckCards = {};
        (got[1].cards || []).forEach(function (c) { deckCards[c.name] = c; });
        host.innerHTML = artBody(d);
      });
    };
    var run = function (start, doing, undoable) {
      say(doing);
      return start.then(function (res) { return artPoll(res.job.id); }).then(function (done) {
        return reread().then(function () {
          var undo = host.querySelector('[data-act="art-undo"]');
          if (undo && undoable) undo.hidden = false;
          say(artDoneLine(done));
          return done;
        });
      }).catch(function (e) { say('Not written: ' + e.message); });
    };
    host.addEventListener('change', function (ev) {
      if (!ev.target.matches('[data-act="art-loose"]')) return;
      var only = ev.target.checked;
      Array.prototype.forEach.call(host.querySelectorAll('.art-tile'), function (t) {
        t.hidden = only && !t.hasAttribute('data-loose');
        t.style.display = t.hidden ? 'none' : '';
      });
    });
    host.addEventListener('click', function (ev) {
      var act = ev.target.closest('[data-act]');
      var name = act && act.getAttribute('data-act');
      if (name === 'art-copy') {
        act.disabled = true;
        artPaste(d).then(function (o) {
          var copied = navigator.clipboard && navigator.clipboard.writeText
            ? navigator.clipboard.writeText(o.text).then(function () { return true; }, function () { return false; })
            : Promise.resolve(false);
          return copied.then(function (ok) {
            say((ok ? 'Copied. Paste it at manapool.com/add-deck.' : 'Could not reach the clipboard.') +
                artCheckLine(o.check, o.unpinned));
            act.setAttribute('data-paste-lines', String(o.text.split('\n').filter(Boolean).length));
          });
        }).catch(function (e) { say('Could not build the paste: ' + e.message); })
          .then(function () { act.disabled = false; });
        return;
      }
      if (name === 'art-pin') {
        act.disabled = true;
        run(Api.call('art/pin-shown', { slug: d.slug }), 'Pinning every card to the art shown\u2026', true);
        return;
      }
      if (name === 'art-undo') {
        act.disabled = true;
        run(Api.call('art/undo', { slug: d.slug }), 'Undoing\u2026', false);
        return;
      }
      var thumb = ev.target.closest('.printing-thumb');
      if (thumb) {
        var picker = thumb.closest('.art-picker');
        var row = artRows(d)[Number(picker.getAttribute('data-for'))];
        var foilBox = picker.querySelector('.printing-foil input');
        var pick = { card: row.name, set: thumb.getAttribute('data-set'),
                     collector_number: thumb.getAttribute('data-cn'),
                     foil: Printings.foilFor(thumb, !!(foilBox && foilBox.checked)) };
        // A SPLIT CARD KEEPS ITS OTHER ARTS: this tile moves, its copies with it.
        var mine = artRows(d).filter(function (r) { return artKey(r.name) === artKey(row.name) && r.pinned; });
        var pins = mine.length > 1 ? mine.map(function (r) {
          var same = r.set === row.set && String(r.collector_number) === String(row.collector_number);
          return same ? Object.assign({}, pick, { quantity: r.quantity })
                      : { card: r.name, set: r.set, collector_number: r.collector_number,
                          foil: r.foil, quantity: r.quantity };
        }) : [pick];
        run(Api.call('art/set', { slug: d.slug, pins: pins }), 'Writing ' + row.name + '\u2026', true);
        return;
      }
      var tile = ev.target.closest('.art-tile.can-pick');
      if (!tile) return;
      var open = host.querySelector('.art-picker');
      var wasThis = open && open.getAttribute('data-for') === tile.getAttribute('data-art');
      if (open) open.remove();
      Array.prototype.forEach.call(host.querySelectorAll('.art-tile.is-open'), function (t) { t.classList.remove('is-open'); });
      if (wasThis) return;
      tile.classList.add('is-open');
      var rowNow = artRows(d)[Number(tile.getAttribute('data-art'))];
      var box = document.createElement('div');
      box.className = 'art-picker printing-strip';
      box.setAttribute('data-for', tile.getAttribute('data-art'));
      box.innerHTML = '<span class="printing-status">loading printings\u2026</span>';
      // After the tile's row, so the strip opens under the card rather than at the foot.
      var after = tile;
      var top = tile.offsetTop;
      while (after.nextElementSibling && after.nextElementSibling.offsetTop === top) after = after.nextElementSibling;
      after.parentNode.insertBefore(box, after.nextElementSibling);
      Api.call('printings', { name: rowNow.name }).then(function (res) {
        var list = (res && res.printings) || [];
        box.innerHTML = list.length
          ? Printings.stripHtml(list.slice().reverse(), rowNow, { prices: true }) +
            (res.truncated ? '<span class="printing-status">more printings than this shows</span>' : '')
          : '<span class="printing-status">Scryfall lists no printings for this name</span>';
      }).catch(function (e) {
        box.innerHTML = '<span class="printing-status">could not list printings: ' + esc(e.message) + '</span>';
      });
    });
  }

  function artDoneLine(done) {
    if (!done) return 'Done.';
    var bits = [];
    if (done.changed === false) bits.push('Already on that art.');
    else if (done.cards) bits.push(done.cards.length + ' card(s) pinned. Not a version; undo is here.');
    else bits.push('Done.');
    (done.notes || []).forEach(function (n) { bits.push(n + '.'); });
    (done.skipped || []).forEach(function (s) { bits.push('Skipped ' + s.name + ': ' + s.why + '.'); });
    ((done.refresh || {}).failures || []).forEach(function (f) { bits.push('Failed: ' + f + '.'); });
    return bits.join(' ');
  }

  function artCheckLine(check, unpinned) {
    var bits = [];
    if (unpinned && unpinned.length) bits.push(unpinned.length + ' line(s) not pinned: the shop chooses their art.');
    if (check && check.error) bits.push('Stock check did not run: ' + check.error);
    if (check && !check.error) {
      bits.push('Cards $' + (check.subtotal_cents / 100).toFixed(2) + ' at NM as of ' +
                String(check.as_of || '').slice(0, 10) + ', before shipping and fees.');
      (check.unfillable || []).forEach(function (l) { bits.push('Cannot fill ' + l.line + ': ' + l.status + '.'); });
      (check.unpriced || []).forEach(function (l) { bits.push('No price for ' + l.line + ': ' + l.status + '.'); });
    }
    return bits.length ? ' ' + bits.join(' ') : '';
  }

  /* Which chapter you are reading, marked in the nav. Presentation only. */
  function wireNav() {
    if (!window.IntersectionObserver) return;
    var links = {};
    Array.prototype.forEach.call(document.querySelectorAll('.dossier-nav a'), function (a) {
      links[a.getAttribute('data-ch')] = a;
    });
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (!e.isIntersecting) return;
        Object.keys(links).forEach(function (k) { links[k].classList.toggle('is-here', k === e.target.id); });
      });
    }, { rootMargin: '-20% 0px -70% 0px' });
    Array.prototype.forEach.call(document.querySelectorAll('.chapter'), function (c) { io.observe(c); });
  }

  function pickerHTML(decks, current) {
    // No volume numbers. "Vol. 999 KIANNE" is the magazine's sentinel for an
    // unnumbered issue leaking onto the workbench, and volume/issue/newsstand is
    // vocabulary the product retired. A deck has a name; that is the label.
    // Locked decks lead, because that is the question the front door asks.
    var sorted = decks.slice().sort(function (a, b) {
      return (b.locked ? 1 : 0) - (a.locked ? 1 : 0) || a.slug.localeCompare(b.slug);
    });
    return 'Decks: ' + sorted.map(function (d) {
      var label = d.slug + (d.locked ? ' \u25c6' : '');
      return d.slug === current ? '<b>' + esc(label) + '</b>'
        : '<a href="?deck=' + esc(d.slug) + '">' + esc(label) + '</a>';
    }).join(' · ');
  }

  function boot() {
    // The manifest is written by `manamap pilot build-index` from the same scan
    // that builds the newsstand: it carries the deck list and each deck's passing
    // stack filenames, because a browser can list neither.
    getJSON(BASE + 'index.json').then(function (manifest) {
      if (!manifest || !manifest.decks || !manifest.decks.length) {
        document.getElementById('status').textContent =
          'No deck manifest — run `manamap pilot build-index`.';
        return;
      }
      var decks = manifest.decks;
      var want = new URLSearchParams(location.search).get('deck');
      var entry = decks.filter(function (d) { return d.slug === want; })[0] || decks[0];
      document.getElementById('deckPicker').innerHTML = pickerHTML(decks, entry.slug);

      var jobs = Object.keys(FILES).map(function (k) {
        return getJSON(BASE + entry.slug + '/' + FILES[k])
          .then(function (v) { return [k, v]; });
      });
      var stackJobs = (entry.stack_files || []).map(function (f) {
        return getJSON(BASE + entry.slug + '/stacks/' + f);
      });
      // The manifest names these because a browser cannot list a directory. Without
      // it the page can fetch only what it knows the name of, which is why the
      // dossier showed no simulation, no experiment and no prescription for a year.
      function dirJobs(key, dir) {
        return (entry[key] || []).map(function (f) {
          return getJSON(BASE + entry.slug + '/' + dir + '/' + f);
        });
      }
      var simJobs = dirJobs('sim_runs', 'sim');
      var expJobs = dirJobs('experiments', 'experiments');
      var rxJobs = dirJobs('prescriptions', 'prescriptions');
      var logJob = (entry.has || {}).log
        ? fetch(BASE + entry.slug + '/log.jsonl').then(function (r) {
            return r.ok ? r.text() : '';
          }).catch(function () { return ''; })
        : Promise.resolve('');
      var debriefJob = (entry.has || {}).log_annotations
        ? getJSON(BASE + entry.slug + '/log_annotations.json') : Promise.resolve(null);
      // GATED ON THE MANIFEST, not fetched unconditionally like FILES: a deck
      // with no logged games has no artifact, and a 404 read as "absent" is the
      // ambiguity the `has` map exists to resolve.
      // THE DECK CONTEXT, gated on the manifest like the log: no context, no fetch,
      // no 404 read as "absent".
      var contextJob = (entry.has || {}).context
        ? fetch(BASE + entry.slug + '/CONTEXT.md', { cache: 'no-cache' }).then(function (r) {
            return r.ok ? r.text() : '';
          }).catch(function () { return ''; })
        : Promise.resolve('');
      // The Decklist reads it on every deck now, Context or not.
      var cardsJob = getJSON(BASE + entry.slug + '/cards.json');
      // The art gallery reads the list as written: only a line can say it is pinned.
      var listJob = fetch(BASE + entry.slug + '/decklist.txt', { cache: 'no-cache' })
        .then(function (r) { return r.ok ? r.text() : ''; }).catch(function () { return ''; });
      var picardJob = (entry.has || {}).captains_log
        ? getJSON(BASE + entry.slug + '/captains_log.json') : Promise.resolve(null);
      // THE HANDBOOK'S AUTHORED HALF (2026-11-22), gated on the manifest like the
      // log: the pilot notes' prose and the procedures.
      var proseJob = (entry.has || {}).manual_prose
        ? getJSON(BASE + entry.slug + '/manual_prose.json') : Promise.resolve(null);
      var procJob = (entry.has || {}).poh_procedures
        ? getJSON(BASE + entry.slug + '/poh_procedures.json') : Promise.resolve(null);
      // `audit.json` for its `not_measured` map, which `info.audit` does not carry.
      // Only a non-Commander deck has one, so only that deck pays the fetch.
      var auditJob = (entry.format && entry.format !== 'commander')
        ? getJSON(BASE + entry.slug + '/audit.json') : Promise.resolve(null);

      return Promise.all([Promise.all(jobs), Promise.all(stackJobs),
                          Promise.all(simJobs), Promise.all(expJobs),
                          Promise.all(rxJobs), logJob, debriefJob, picardJob,
                          contextJob, cardsJob, auditJob, listJob, proseJob, procJob])
        .then(function (both) {
          var d = { stacks: both[1].filter(Boolean) };
          both[0].forEach(function (p) { d[p[0]] = p[1]; });
          d.sims = both[2].filter(Boolean);
          d.context = both[8] || '';
          d.cards = both[9];
          d.audit = both[10];
          d.listText = both[11] || '';
          d.prose = both[12];
          d.procedures = both[13];
          // By name, for every panel that draws a card's art: the row IS the
          // sleeved printing. Empty when the page did not fetch cards.json.
          deckCards = {};
          (((d.cards || {}).cards) || []).forEach(function (c) { deckCards[c.name] = c; });
          d.experiments = both[3].filter(Boolean);
          d.prescriptions = both[4].filter(Boolean);
          // JSONL, one game per line — the log is append-only and authored.
          d.log = String(both[5] || '').split('\n').filter(Boolean).map(function (ln) {
            try { return JSON.parse(ln); } catch (e) { return null; }
          }).filter(Boolean);
          d.debrief = both[6];
          d.captainsLog = both[7];
          // From the MANIFEST, not from issue.json — an unpublished deck has no
          // issue.json at all, so reading the flag off `d.issue` would always be
          // undefined and the dead-link guard would never fire.
          d.published = entry.published !== false;
          // The manifest entry itself, for the panels that need to know what
          // KIND of deck this is rather than what artifacts it has — whether it
          // is sleeved, above all. An empty log means something different on a
          // locked deck than on a build plan.
          d.entry = entry;
          d.slug = entry.slug;
          // A BRANCH'S MAP NEEDS A SECOND ROUND TRIP, and it is chained rather
          // than batched because the branch's NAME only arrives with info.json,
          // which is in the batch above. The alternative is naming branch files
          // in the manifest the way `stack_files` are — worth doing if branches
          // ever multiply, and overkill for a fetch that only fires on a deck
          // that has one.
          var bs = ((d.info || {}).branches) || [];
          var b = bs.filter(function (x) { return !x.unreadable && !branchDecided(x); })[0];
          if (!b) { render(entry.slug, d); return; }
          getJSON(BASE + entry.slug + '/branches/' + b.name + '/deck_map.json')
            .then(function (m) { d.branchMap = m; })
            .catch(function () { d.branchMap = null; })
            .then(function () { render(entry.slug, d); });
        });
    }).catch(function (e) {
      document.getElementById('status').textContent = 'Could not load the dossier: ' + e;
    });
  }

  /* The one thing this page needs a global for: the copy button on an absent
   * section's command. Assigned here, at the end, rather than referenced from
   * anything that runs during evaluation — the boot-order trap `mana-map.js`
   * documents (touching a global inside the IIFE that defines it aborts the
   * IIFE, so the global is never exported and every later file fails too). */
  window.Deck = {
    /* Run one deterministic measurement and show the result.
     *
     * A RELOAD, not a re-render. The dossier composes fifteen artifacts at
     * boot and a measurement writes two of them (its own, plus the `info.json`
     * the server refreshes); patching the live object would be a second,
     * partial version of that composition, free to disagree with the one the
     * page was built from. Two seconds of work is not the place to invent a
     * cache-coherence problem. */
    measure: function (btn, slug, stage) {
      if (btn.disabled) return;
      btn.disabled = true;
      var was = btn.textContent;
      btn.textContent = 'Measuring…';
      Api.call('deck/measure', { slug: slug, stage: stage }).then(function () {
        btn.textContent = 'Done — reloading';
        location.reload();
      }).catch(function (e) {
        // Named, never silent: the server refuses for real reasons (a missing
        // dependency, a stage it will not run) and every one of them is
        // something the pilot can act on.
        btn.disabled = false;
        btn.textContent = was;
        var p = document.createElement('p');
        p.className = 'ev todo-blocked';
        p.textContent = String(e && e.message ? e.message : e);
        btn.parentElement.insertBefore(p, btn.nextSibling);
      });
    },
    /* Write a starting version of an authored file. Same shape as `measure`,
     * and separate on purpose: one runs a measurement, the other hands you a
     * draft of something only you can finish, and a single verb for both would
     * make a draft look like a result. */
    draft: function (btn, slug, stage) {
      if (btn.disabled) return;
      btn.disabled = true;
      var was = btn.textContent;
      btn.textContent = 'Drafting…';
      Api.call('deck/scaffold', { slug: slug, stage: stage }).then(function () {
        btn.textContent = 'Drafted — reloading';
        location.reload();
      }).catch(function (e) {
        btn.disabled = false;
        btn.textContent = was;
        var p = document.createElement('p');
        p.className = 'ev todo-blocked';
        p.textContent = String(e && e.message ? e.message : e);
        btn.parentElement.insertBefore(p, btn.nextSibling);
      });
    },
    copy: function (btn) {
      var text = (btn.querySelector('code') || {}).textContent || '';
      var say = btn.querySelector('.todo-copy');
      var done = function (ok) {
        if (!say) return;
        say.textContent = ok ? 'copied' : 'select and copy';
        setTimeout(function () { say.textContent = 'copy'; }, 1600);
      };
      // `navigator.clipboard` needs a secure context, and this page is served
      // over plain http from localhost — which IS secure by the spec, but not
      // everywhere it might be opened. Report the failure rather than looking
      // like a button that does nothing.
      if (navigator.clipboard && navigator.clipboard.writeText) {
        navigator.clipboard.writeText(text).then(function () { done(true); },
                                                 function () { done(false); });
      } else { done(false); }
    },
  };

  /* Ask ONCE whether there is a server, and what it will run.
   *
   * Both are absent on the deployed site, and that is a supported shape rather
   * than a fault: the page renders its static half and prints the command. The
   * boot does not WAIT on this — a probe that has to answer before anything
   * draws would make the dossier's speed depend on a server it may not have.
   */
  function boot_() {
    if (window.Api && Api.probe) {
      Api.probe().then(function (ok) {
        if (!ok) return null;
        return Api.call('deck/measures', {}).then(function (r) {
          measures = r.stages || null;
          drafts = r.drafts || [];
        });
      }).catch(function () { measures = null; })
        .then(function () { boot(); });
      return;
    }
    boot();
  }

  /* WHAT THIS TAB HAS OPEN, for Jarvis (PRD v2 Step 7; `page-state.js`). A pure
   * read, polled every 1.5 s: the deck on screen, the card link under keyboard
   * focus or the pointer (the card being read), and the Cards-by-role filter's
   * non-empty controls. Before the dossier renders, `?deck=` is the best answer. */
  if (window.PageState) PageState.register(function () {
    var s = { deck: shownSlug || new URLSearchParams(location.search).get('deck') || undefined };
    var ae = document.activeElement;
    var held = (ae && ae.closest && ae.closest('a.cardref, a.cardname'))
      || document.querySelector('a.cardref:hover, a.cardname:hover');
    if (held) s.focus = held.getAttribute('data-card') || undefined;
    var f = {};
    Array.prototype.forEach.call(document.querySelectorAll('.ctx-filter [data-f]'), function (el) {
      if (el.value) f[el.getAttribute('data-f')] = el.value;
    });
    s.filters = f;
    return s;
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', boot_);
  } else { boot_(); }
})();
