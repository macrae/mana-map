/* THE GOLDFISH PAGE (2026-12-12) — viz/goldfish.html?deck=<slug>, local only; with no
 * deck, every profiled deck side by side (goldfish-fleet.js, 2026-12-13).
 *
 * One read per deck, `/api/goldfish?slug=` (pilot/experiments.py `dashboard`): the
 * deck's declared profile joined to the reading on disk and to its experiment log. This
 * page COMPUTES NOTHING: every figure, interval, direction and definition is the
 * server's. A figure the server did not send is drawn absent with its reason.
 */
(function () {
  'use strict';
  const C = window.GfCharts, esc = C.esc;
  let doc = null;
  let col = null;           // the experiment table's chosen rows (labels), null = gate and win

  const $ = function (id) { return document.getElementById(id); };
  const slugNow = function () { return new URLSearchParams(location.search).get('deck'); };
  const short = function (s) { return s ? String(s).slice(0, 8) : '–'; };
  const better = function (k) { return k.better_is ? '<span class="jb-dim">' + esc(k.better_is) + ' is better</span>' : ''; };
  const interval = function (k) {
    return k.ci95 ? C.fig(k.ci95[0], k.unit) + ' to ' + C.fig(k.ci95[1], k.unit) : '–';
  };

  // ── A KPI: the figure, its interval, the row by turn ────────────────
  function kpi(k, big) {
    const head = '<div class="gf-kpi-name">' + esc(k.name || k.row) + ' <span class="jb-chip">' + esc(k.tier) + '</span></div>'
      + '<div class="gf-kpi-row">' + esc(k.row || 'no goldfish row reads it') + '</div>';
    const body = k.absent
      ? '<p class="jb-dim gf-absent">absent: ' + esc(k.absent) + '</p>'
      : '<div class="gf-fig' + (big ? ' gf-big' : '') + '"><b>' + C.fig(k.rate, k.unit) + '</b>'
        + ' <span class="jb-dim">' + interval(k) + ' · ' + (k.n || '–') + ' games</span></div>'
        + (k.curve ? C.curve(k.curve, { mark: k.turn, unit: k.unit, big: big })
           : k.parts ? '<table class="jb-table gf-parts"><tbody>' + k.parts.map(function (p) {
               return '<tr data-gf-part><td>' + esc(p.label) + '</td><td class="jb-forest-cell">' + C.dot(p, 'rate') + '</td></tr>'; }).join('')
             + '</tbody></table><p class="jb-dim">the gate is every condition at once</p>'
           : '<p class="jb-dim">one figure a game: no turn to draw it by</p>');
    const s = k.sets_up;
    const sets = s ? '<div class="gf-sets" data-gf-sets><div class="jb-dim">' + esc(s.win) + ', by whether the gate was cleared (bar length: share of games; filled: went on to win)</div>'
      + C.funnel(s) + '<span class="jb-dim">' + esc(s.win) + ' when the gate was</span> cleared <b>'
      + C.fig(s.cleared.rate, 'rate') + '</b> <span class="jb-dim">(' + C.fig(s.cleared.ci95[0], 'rate') + ' to ' + C.fig(s.cleared.ci95[1], 'rate') + ', '
      + s.cleared.n + ' games)</span> · missed <b>' + C.fig(s.missed.rate, 'rate') + '</b> <span class="jb-dim">(' + C.fig(s.missed.ci95[0], 'rate')
      + ' to ' + C.fig(s.missed.ci95[1], 'rate') + ', ' + s.missed.n + ' games)</span></div>' : '';
    return '<div class="gf-kpi' + (big ? ' gf-kpi-big' : '') + '" data-gf-kpi="' + esc(k.row || k.name) + '">' + head + body + sets
      + (k.why ? '<p class="gf-why">' + esc(k.why) + '</p>' : '') + '</div>';
  }

  // ── Guardrails: a table, no pass or fail (no threshold is declared) ──
  function guardrails(rows) {
    if (!rows.length) return '';
    return '<section class="jb-panel jb-wide" id="gfGuard"><h2>Guardrails <span class="jb-count">what a change must not break; no threshold is declared, so nothing here passes or fails</span></h2>'
      + '<table class="jb-table"><thead><tr><th>row</th><th>figure</th><th>95% interval</th><th>by turn</th><th></th><th>why it is watched</th></tr></thead><tbody>'
      + rows.map(function (g) {
          return '<tr data-gf-guard="' + esc(g.row) + '"><td>' + esc(g.row) + '</td>'
            + (g.absent ? '<td colspan="3" class="jb-dim">absent: ' + esc(g.absent) + '</td>'
                        : '<td><b>' + C.fig(g.rate, g.unit) + '</b></td><td>' + interval(g) + '</td><td>'
                          + (g.curve ? C.curve(g.curve, { spark: true, mark: g.turn, unit: g.unit }) : '') + '</td>')
            + '<td>' + better(g) + '</td><td class="jb-dim">' + esc(g.why || '') + '</td></tr>'; }).join('')
      + '</tbody></table></section>';
  }

  // ── How it wins: the kill at the win's turn, split by route ─────────
  function routes(rt) {
    if (!rt) return '';
    const rows = rt.rows || [];
    const alt = rt.alt_sources || {};
    const altSay = Object.keys(alt).map(function (k) { return esc(k.replace(/_/g, ' ')) + ' ' + C.fig(alt[k], 'rate'); }).join(', ');
    return '<section class="jb-panel jb-wide" id="gfRoutes"><h2>How it wins <span class="jb-count">the kill, split by what dealt it; the three add up to the kill, and nobody blocks</span></h2>'
      + (rt.absent ? '<p class="jb-dim">absent: ' + esc(rt.absent) + '</p>'
        : '<table class="jb-table"><tbody>' + rows.map(function (r) {
            return '<tr data-gf-route="' + esc(r.row) + '"><td>' + esc(r.row) + '</td>'
              + (r.absent ? '<td colspan="2" class="jb-dim">absent: ' + esc(r.absent) + '</td>'
                : '<td class="jb-forest-cell">' + C.dot(r, 'rate', 1) + '</td><td>'
                  + (r.curve ? C.curve(r.curve, { spark: true, mark: r.turn, unit: 'rate' }) : '') + '</td>')
              + '</tr>'; }).join('') + '</tbody></table>'
          + (altSay ? '<p class="jb-dim">The third route by T10, by clock, as shares of all games: ' + altSay + '.</p>' : ''))
      + '</section>';
  }

  // ── At the table: the pilot's marks on his logged games, beside the goldfish ──
  function table(tb, gateK) {
    if (!tb) return '';
    const say = function (c) {
      return c && c.games ? '<b>' + c.won + ' of ' + c.games + '</b> <span class="jb-dim">(' + C.fig(c.ci95[0], 'rate') + ' to ' + C.fig(c.ci95[1], 'rate') + ')</span>'
        : '<span class="jb-dim">no game marked</span>';
    };
    const turns = function (key, what) {
      const c = tb[key];
      if (!c) return '<li class="jb-dim">' + what + ': not marked yet</li>';
      return '<li>' + what + ': ' + (key === 'game_turns' ? '' : c.happened + ' of ' + c.marked + ' marked games')
        + (c.median != null ? (key === 'game_turns' ? 'turn ' : ', turn ') + c.median + ' at the median (' + c.min + ' to ' + c.max + ')' : '') + '</li>';
    };
    const s = gateK && gateK.sets_up;
    const gate = tb.gate
      ? '<p data-gf-table-gate>Won when the gate was cleared: ' + say(tb.gate.cleared) + ' · when missed: ' + say(tb.gate.missed)
        + (s ? '<br><span class="jb-dim">The goldfish, for the same split: ' + C.fig(s.cleared.rate, 'rate') + ' and ' + C.fig(s.missed.rate, 'rate')
          + ' (' + esc(s.win) + ' against one opponent who never blocks; a table win is a different thing)</span>' : '') + '</p>'
      : '<p class="jb-dim">No game carries <code>gate_cleared</code> yet.</p>';
    return '<section class="jb-panel jb-wide" id="gfTable"><h2>At the table <span class="jb-count">' + tb.games + ' logged games, '
      + tb.marked + ' with marks; a handful of games is a handful, so nothing here is tested</span></h2>'
      + gate + '<ul class="gf-table-turns">' + turns('game_turns', 'the game ended') + turns('wiped_turn', 'a wipe took the board')
      + turns('commander_removed_turn', 'the commander was removed') + '</ul>'
      + '<p class="jb-dim">Mark a game: <code>manamap pilot deck-notes ' + esc(doc.slug) + ' mark &lt;id&gt; --mark gate_cleared=1 --mark game_turns=9 --mark wiped_turn=6 --mark commander_removed_turn=0</code></p></section>';
  }

  // ── Under pressure: each declared hit, clean against hit ────────────
  function stress(tests, heads, routeRows) {
    if (!tests.length) return '';
    const line = function (t) {
      const run = t.run;
      const cell = function (row) { return run && (run.rows || []).find(function (r) { return r.row === row && r.delta != null; }); };
      const landed = run && run.landed && run.landed.landed_share != null
        ? Math.round(100 * run.landed.landed_share) + '% of games' : '–';
      return '<tr data-gf-hit="' + esc(t.label) + '"><td>' + esc(t.label)
        + (t.standard ? ' <span class="jb-chip" data-gf-standard>every deck</span>' : '')
        + (run && run.stale ? ' <span class="jb-chip jb-stale">older model</span>' : '')
        + '<div class="jb-dim">' + esc(t.why || '') + '</div></td>'
        + (run ? heads.map(function (h) {
              const r = cell(h.row);
              return '<td class="jb-forest-cell">' + C.pair(r, h.unit) + (r ? '<div class="jb-dim">' + C.dfig(r.delta, r.champion, h.unit)
                + (r.ci95_diff ? ', ' + C.dfig(r.ci95_diff[0], r.champion, h.unit) + ' to ' + C.dfig(r.ci95_diff[1], r.champion, h.unit) : '') + '</div>' : '') + '</td>'; }).join('')
              + '<td class="gf-hit-routes">' + hitRoutes(run) + '</td>'
              + '<td class="jb-dim">' + landed + '</td><td class="jb-dim">' + (run.iterations || '–') + '</td>'
            : '<td colspan="' + (heads.length + 3) + '" class="jb-dim">' + esc(t.absent) + '</td>')
        + '</tr>' + sweep(t) + answered(t);
    };
    // The same hit answered (2026-12-13): an answer in hand stops it, from what the turn left
    // untapped and when held up. Unanswered is the floor; held up is a ceiling.
    const MODES = { left: 'answered from what the turn left', held: 'answered when held up' };
    const answered = function (t) {
      if (!t.answered) return '';
      const one = function (m) {
        const a = t.answered[m];
        if (!a) return '<div class="jb-dim">' + MODES[m] + ': no run logged</div>';
        const share = a.landed && a.landed.answered_share != null ? C.fig(a.landed.answered_share, 'rate') : '–';
        return '<div class="gf-answer-row" data-gf-answered="' + m + '"><span class="jb-dim">' + MODES[m] + ' (in ' + share + ' of games):</span> '
          + heads.map(function (h) {
              const r = (a.rows || []).find(function (x) { return x.row === h.row && x.delta != null; });
              return esc(h.row) + ' ' + (r ? '<b>' + C.dfig(r.delta, r.champion, h.unit) + '</b>'
                + (r.ci95_diff ? ' <span class="jb-dim">(' + C.dfig(r.ci95_diff[0], r.champion, h.unit) + ' to ' + C.dfig(r.ci95_diff[1], r.champion, h.unit) + ')</span>' : '')
                : '<span class="jb-dim">–</span>'); }).join(' · ')
          + (a.stale ? ' <span class="jb-chip jb-stale">older model</span>' : '') + '</div>';
      };
      return '<tr class="gf-answered" data-gf-answer="' + esc(t.label) + '"><td class="jb-dim">the same hit, answered</td><td colspan="'
        + (heads.length + 3) + '">' + ['left', 'held'].map(one).join('') + '</td></tr>';
    };
    // The same hit at other turns (`stress --sweep`): its cost on the gate and the win by
    // the turn it lands, the declared turn marked. Each turn is its own paired run.
    const sweep = function (t) {
      if (!t.sweep) return '';
      const one = function (h) {
        return '<div class="gf-sweep-row"><span class="jb-dim">' + esc(h.row) + ':</span> ' + t.sweep.map(function (w) {
          const r = (w.rows || []).find(function (x) { return x.row === h.row && x.delta != null; });
          const mark = w.turn === declaredTurn(t) ? ' gf-sweep-mark' : '';
          return '<span class="gf-sweep-cell' + mark + '" data-gf-sweep-turn="' + w.turn + '">T' + w.turn + ' '
            + (r ? '<b>' + C.dfig(r.delta, r.champion, h.unit) + '</b>' + (r.ci95_diff ? ' <span class="jb-dim">(' + C.dfig(r.ci95_diff[0], r.champion, h.unit)
              + ' to ' + C.dfig(r.ci95_diff[1], r.champion, h.unit) + ')</span>' : '') : '<span class="jb-dim">–</span>')
            + (w.stale ? ' <span class="jb-chip jb-stale">older model</span>' : '') + '</span>'; }).join(' · ') + '</div>';
      };
      return '<tr class="gf-sweep" data-gf-sweep="' + esc(t.label) + '"><td class="jb-dim">the same hit by the turn it lands</td><td colspan="'
        + (heads.length + 3) + '">' + heads.map(one).join('') + '</td></tr>';
    };
    const declaredTurn = function (t) { const m = /turn (\d+)/.exec(t.label || ''); return m ? +m[1] : null; };
    // The kill by route, clean against hit: which route the hit takes away.
    const hitRoutes = function (run) {
      return (routeRows || []).map(function (rr) {
        const r = (run.rows || []).find(function (x) { return x.row === rr.row && x.delta != null; });
        return r ? '<div data-gf-hit-route="' + esc(rr.row) + '">' + esc(String(rr.row).split(': ')[1] || rr.row) + ' '
          + C.fig(r.champion, 'rate') + ' → ' + C.fig(r.branch, 'rate') + '</div>' : ''; }).join('')
        || '<span class="jb-dim">not read on this run</span>';
    };
    return '<section class="jb-panel jb-wide" id="gfStress"><h2>Under pressure <span class="jb-count">one scripted hit on the same seeds; nothing is cast in response unless the row says answered</span></h2>'
      + '<table class="jb-table"><thead><tr><th>the hit</th>'
      + heads.map(function (h) { return '<th>' + esc(h.row) + '<br><span class="jb-dim">clean ○ against hit ●</span></th>'; }).join('')
      + '<th>' + esc(routeRows && routeRows.length ? String(routeRows[0].row).split(':')[0] : 'the kill') + ', by route<br><span class="jb-dim">clean → hit</span></th>'
      + '<th>landed in</th><th>games</th></tr></thead><tbody>' + tests.map(line).join('') + '</tbody></table></section>';
  }

  // ── Experiments: theses, and every run's lift on the chosen rows ────
  function experiments(ex, rows, heads) {
    const cols = (col || heads.map(function (h) { return h.row; })).slice(0, 2);
    const unit = function (row) { const k = rows.find(function (r) { return r.row === row; }); return k && k.unit; };
    const cell = function (run, row) { return (run.rows || []).find(function (r) { return r.row === row && r.delta != null; }); };
    const spans = cols.map(function (row) {
      let m = 0;
      ex.runs.forEach(function (run) {
        const r = cell(run, row);
        if (r) (r.ci95_diff || []).concat([r.delta]).forEach(function (v) { m = Math.max(m, Math.abs(v)); });
      });
      return m || 1;
    });
    const picker = function (i) {
      return '<select class="gf-pick" data-gf-pick="' + i + '">' + rows.filter(function (r) { return r.row; }).map(function (r) {
        return '<option' + (r.row === cols[i] ? ' selected' : '') + '>' + esc(r.row) + '</option>'; }).join('') + '</select>';
    };
    const line = function (run) {
      return '<tr class="jb-run' + (run.stale ? ' jb-stale-run' : '') + '" data-gf-run="' + run.n + '"><td class="jb-dim">#' + run.n + ' ' + esc(run.kind) + '</td>'
        + '<td>' + esc(run.label) + (run.group ? ' <span class="jb-chip">' + esc(run.group) + '</span>' : '')
        + (run.stale ? ' <span class="jb-chip jb-stale">older model</span>' : '') + '</td>'
        + cols.map(function (row, i) { return '<td class="jb-forest-cell">' + C.forest(cell(run, row), spans[i], unit(row)) + '</td>'; }).join('')
        + '<td class="jb-dim">' + (run.iterations || '–') + '</td></tr>';
    };
    const wide = 3 + cols.length;
    const body = ex.theses.map(function (t) {
      const mine = ex.runs.filter(function (r) { return r.thesis === t.id; });
      return '<tr class="jb-thesis" data-gf-thesis="' + esc(t.id) + '"><td colspan="' + wide + '"><b>' + esc(t.question) + '</b> <span class="jb-chip jb-'
        + esc(t.state) + '">' + esc(t.state) + '</span>'
        + (t.row ? ' <span class="jb-dim">expects to move: ' + esc(t.row) + '</span>' : '')
        + (t.why ? ' <span class="jb-dim">— ' + esc(t.why) + '</span>' : '')
        + (mine.length ? '' : ' <span class="jb-dim">no runs yet</span>') + '</td></tr>' + mine.map(line).join('');
    }).join('');
    const loose = ex.runs.filter(function (r) { return !r.thesis; });
    const rest = loose.length ? '<tr class="jb-thesis" data-gf-thesis=""><td colspan="' + wide
      + '"><span class="jb-dim">No thesis: hits and cards tried against the plan as it is</span></td></tr>' + loose.map(line).join('') : '';
    return '<section class="jb-panel jb-wide" id="gfRuns"><h2>Experiments <span class="jb-count">' + ex.runs.length + ' logged; each its own paired comparison, and separate runs do not add</span></h2>'
      + (ex.runs.length || ex.theses.length
        ? '<table class="jb-table jb-runs"><thead><tr><th></th><th>run: the clean list against the change</th>'
          + cols.map(function (c, i) { return '<th>' + picker(i) + '<br><span class="jb-dim">difference, 95% interval, 0 at centre</span></th>'; }).join('')
          + '<th>games</th></tr></thead><tbody>' + body + rest + '</tbody></table>'
          + '<p class="jb-dim">Grey: the run could not tell it from zero.</p>'
        : '<p class="jb-dim">Nothing logged. <code>manamap pilot stress ' + esc(doc.slug) + '</code> writes a run per hit; <code>try … --thesis ID</code> or <code>--log</code> writes a swap.</p>')
      + '</section>';
  }

  // ── Across versions: each snapshot of the pinned list, oldest first ──
  function history(snaps, heads) {
    if (!snaps.length) {
      return '<section class="jb-panel jb-wide" id="gfHistory"><h2>Across versions</h2><p class="jb-dim">No snapshot yet. <code>manamap pilot experiments '
        + esc(doc.slug) + ' --snapshot</code> records the pinned list\'s figures; one line per list and model.</p></section>';
    }
    const tops = heads.map(function (h) {
      let m = 0;
      snaps.forEach(function (s) { (s.rows || []).forEach(function (r) { if (r.row === h.row) m = Math.max(m, r.ci95 ? r.ci95[1] : r.rate); }); });
      return m;
    });
    let model = null;
    return '<section class="jb-panel jb-wide" id="gfHistory"><h2>Across versions <span class="jb-count">' + snaps.length
      + ' snapshot' + (snaps.length === 1 ? '' : 's') + '; figures on different models are not comparable</span></h2>'
      + '<table class="jb-table"><thead><tr><th>when</th><th>version</th><th>list</th><th>model</th>'
      + heads.map(function (h) { return '<th>' + esc(h.row) + '</th>'; }).join('') + '<th>games</th></tr></thead><tbody>'
      + snaps.map(function (s) {
          const changed = model !== null && model !== s.model_version;
          model = s.model_version;
          return '<tr data-gf-snap="' + esc(short(s.decklist_sha256)) + '"' + (changed ? ' class="gf-new-model"' : '') + '><td class="jb-dim">' + esc(String(s.at || '').slice(0, 10)) + '</td><td>'
            + esc(s.version || '–') + '</td><td class="jb-dim">' + esc(short(s.decklist_sha256)) + '</td><td class="jb-dim">' + esc(short(s.model_version))
            + (changed ? ' <span class="jb-chip jb-stale">model changed</span>' : '') + '</td>'
            + heads.map(function (h, i) {
                return '<td class="jb-forest-cell">' + C.dot((s.rows || []).find(function (r) { return r.row === h.row; }), h.unit, tops[i]) + '</td>'; }).join('')
            + '<td class="jb-dim">' + (s.iterations || '–') + '</td></tr>'; }).join('')
      + '</tbody></table></section>';
  }

  // ── The read: an agent's commentary over these figures, with its state ──
  // A headline, then two to four titled thoughts in the order of an argument. The
  // findings each one rests on are shown on hover, never in the sentence.
  function said(text, findings, cites) {
    const tip = (cites || []).map(function (id) { return (findings || {})[id]; }).filter(Boolean).join(' · ');
    return '<span' + (tip ? ' title="' + esc(tip) + '"' : '') + '>' + esc(text) + '</span>';
  }
  function theRead(r) {
    if (!r || !r.prose) return '';
    const p = r.prose, f = r.findings;
    const state = !r.current ? '<span class="jb-chip jb-stale" id="gfReadStale">written for an older reading</span>'
      : !r.reviewed ? '<span class="jb-chip jb-stale" id="gfReadUnreviewed">not reviewed</span>' : '';
    return '<section class="gf-read" id="gfRead"><p class="gf-read-head">' + said(p.headline, f, p.headline_cites) + ' ' + state + '</p>'
      + '<div class="gf-read-secs">' + (p.sections || []).map(function (x) {
          return '<div class="gf-read-sec" data-gf-sec><h3>' + esc(x.title) + '</h3><p>' + said(x.body, f, x.cites) + '</p></div>'; }).join('') + '</div>'
      + ((p.open_questions || []).length ? '<div class="gf-read-open"><h3>Still open</h3><ul>' + p.open_questions.map(function (q) {
          return '<li data-gf-open>' + said(q.question, f, q.cites) + ' <span class="jb-chip">' + esc(q.settled_by) + '</span></li>'; }).join('') + '</ul></div>' : '')
      + '<p class="jb-dim gf-read-by">Written by an agent over this page\'s figures; one instrument\'s reading, and a study decides.</p></section>';
  }

  function definitions(rows) {
    const seen = {};
    const items = rows.filter(function (r) { return r.row && r.what && !seen[r.row] && (seen[r.row] = 1); });
    if (!items.length) return '';
    return '<details class="jb-panel jb-wide" id="gfDefs"><summary>What each row counts <span class="jb-count">' + items.length + '</span></summary><dl>'
      + items.map(function (r) { return '<dt>' + esc(r.row) + '</dt><dd>' + esc(r.what) + '</dd>'; }).join('') + '</dl></details>';
  }

  function render() {
    const d = doc;
    $('gfDecks').innerHTML = '<a class="jb-tab' + (d.fleet ? ' is-on' : '') + '" data-gf-deck="" href="goldfish.html">All decks</a>'
      + (d.decks || []).map(function (s) {
      return '<a class="jb-tab' + (s === d.slug ? ' is-on' : '') + '" data-gf-deck="' + esc(s) + '" href="goldfish.html?deck=' + encodeURIComponent(s) + '">' + esc(s) + '</a>'; }).join('');
    if (d.fleet) {
      $('gfAt').innerHTML = window.GoldfishFleet.header(d);
      $('gfPage').innerHTML = window.GoldfishFleet.render(d);
      return;
    }
    if (d.absent) {
      $('gfAt').textContent = d.slug || '';
      $('gfPage').innerHTML = '<p class="jb-absent">' + esc(d.absent) + '</p>';
      return;
    }
    const r = d.reading || {};
    $('gfAt').innerHTML = esc(d.slug) + ' · list ' + esc(short(r.decklist_sha256)) + ' · ' + (r.iterations || '–') + ' games · model ' + esc(short(r.model_version))
      + (r.stale_model ? ' <span class="jb-chip jb-stale" id="gfStaleModel">read on an older model</span>' : '')
      + (r.stale_list ? ' <span class="jb-chip jb-stale" id="gfStaleList">read on an older list</span>' : '');
    const kpis = d.kpis || [], heads = kpis.filter(function (k) { return k.row; }).slice(0, 2);
    const all = kpis.concat(d.guardrails || []);
    $('gfPage').innerHTML = theRead(d.read)
      + '<section class="gf-head">' + kpis.slice(0, 2).map(function (k) { return kpi(k, true); }).join('') + '</section>'
      + (kpis.length > 2 ? '<section class="gf-rest">' + kpis.slice(2).map(function (k) { return kpi(k, false); }).join('') + '</section>' : '')
      + history(d.history || [], heads)
      + guardrails(d.guardrails || [])
      + routes(d.routes)
      + table(d.table, kpis[0])
      + stress(d.stress || [], heads, (d.routes || {}).rows || [])
      + experiments(d.experiments || { theses: [], runs: [] }, all, heads)
      + definitions(all);
  }

  function showAbsent(msg) {
    $('gfAbsent').hidden = false;
    $('gfAbsent').innerHTML = '<p><b>This page is local only.</b> It reads each deck\'s goldfish profile through <code>manamap serve</code>.</p>'
      + '<p class="jb-dim">' + esc(msg) + '</p>';
    $('gfAt').textContent = 'not connected';
  }

  // No deck named: every profiled deck side by side (goldfish-fleet.js).
  function load() {
    const slug = slugNow();
    return Api.call('goldfish', slug ? { slug: slug } : {})
      .then(function (d) { doc = d; col = null; render(); window.scrollTo(0, 0); })
      .catch(function (e) { showAbsent(e.message); });
  }

  // A deck tab or a deck's name moves between the views without reloading the page;
  // the address stays the one to share, and Back returns to the view before.
  document.addEventListener('click', function (e) {
    const a = e.target.closest && e.target.closest('[data-gf-deck], [data-gf-open]');
    if (!a || e.metaKey || e.ctrlKey || e.shiftKey || e.button) return;
    e.preventDefault();
    const slug = a.getAttribute('data-gf-deck') != null ? a.getAttribute('data-gf-deck') : a.getAttribute('data-gf-open');
    window.history.pushState(null, '', 'goldfish.html' + (slug ? '?deck=' + encodeURIComponent(slug) : ''));
    load();
  });
  window.addEventListener('popstate', load);
  window.GoldfishFleet.bind(function () { if (doc && doc.fleet) render(); });

  document.addEventListener('change', function (e) {
    const s = e.target.closest && e.target.closest('[data-gf-pick]');
    if (doc && doc.fleet) return;
    if (!s || !doc) return;
    const heads = (doc.kpis || []).filter(function (k) { return k.row; }).slice(0, 2).map(function (k) { return k.row; });
    col = (col || heads).slice();
    col[+s.getAttribute('data-gf-pick')] = s.value;
    render();
  });

  Api.probe().then(function (ok) {
    if (!ok || !Api.has('goldfish')) {
      showAbsent(ok ? 'this server predates the page — restart `manamap serve`' : (Api.reason || 'no local server — run `manamap serve`'));
      return;
    }
    load();
  });

  window.GoldfishPage = { get data() { return doc; } };
})();
