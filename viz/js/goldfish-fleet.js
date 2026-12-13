/* THE ALL-DECKS GOLDFISH VIEW (2026-12-13) — viz/goldfish.html with no ?deck, local only.
 *
 * One read, `/api/goldfish` with no slug (pilot/experiments.py `fleet`): every profiled
 * deck's own gate and win, every declared hit on them, one goldfish row read across the
 * decks, and the open questions every read left. Like the deck view it COMPUTES NOTHING
 * but the share of games behind a split: no sum, no score, no rank number. Decks are
 * grouped by bracket, the only grouping a comparison is drawn in.
 */
window.GoldfishFleet = (function () {
  'use strict';
  const C = window.GfCharts, esc = C.esc;
  const state = { row: 'killed by T8', on: 'win' };
  const SETTLED = ['model', 'stress', 'thesis', 'games', 'study', 'unsettled'];
  const SETTLED_SAY = {
    model: 'the goldfish has to learn something', stress: 'a stress test would settle it',
    thesis: 'a thesis to try', games: 'only games at the table can say', study: 'a study', unsettled: 'nothing here settles it'
  };

  const link = function (slug) {
    return '<a class="gf-fl-deck" data-gf-open="' + esc(slug) + '" href="goldfish.html?deck=' + encodeURIComponent(slug) + '">' + esc(slug) + '</a>';
  };
  const groups = function (rows) {
    const by = {};
    rows.forEach(function (r) { const g = r.bracket ? r.bracket.group : 'no profile'; (by[g] = by[g] || []).push(r); });
    return Object.keys(by).sort().map(function (g) { return { group: g, rows: by[g] }; });
  };
  const chips = function (r) {
    const rd = r.reading || {}, read = r.read || {};
    return '<span class="jb-chip">' + esc(r.sleeved ? 'sleeved' : 'bench') + '</span>'
      + (rd.stale_model ? ' <span class="jb-chip jb-stale">older model</span>' : '')
      + (rd.stale_list ? ' <span class="jb-chip jb-stale">older list</span>' : '')
      + (read.absent ? ' <span class="jb-chip jb-stale">no read</span>'
         : !read.current ? ' <span class="jb-chip jb-stale">read is old</span>'
         : !read.reviewed ? ' <span class="jb-chip jb-stale">read not reviewed</span>' : '');
  };
  // The gate is named by the pilot's words for it; the win by the row it is read on, since
  // every profile calls its win "the win it sets up".
  const kpiCell = function (k, byRow, routes) {
    if (!k) return '<td class="jb-dim">–</td>';
    const say = byRow ? (k.row || k.name) : String(k.name || k.row).replace(/^the gate:\s*/, '');
    const how = routes ? C.routes(routes) : '';
    return '<td><div class="gf-fl-row">' + esc(say) + '</div>'
      + (k.absent ? '<span class="jb-dim">absent: ' + esc(k.absent) + '</span>' : C.dot(k, k.unit))
      + (how ? '<div class="jb-dim">' + how + '</div>' : '') + '</td>';
  };
  // The gate's split: the win in the games that cleared the gate and in those that missed
  // it, each on its own count. (The share that cleared is the gate's own figure, beside it.)
  const splitCell = function (g) {
    const s = g && g.sets_up;
    if (!s) return '<td class="jb-dim">not read for this gate</td>';
    return '<td class="gf-fl-split" data-gf-split>cleared <b>' + C.fig(s.cleared.rate, 'rate') + '</b> <span class="jb-dim">'
      + s.cleared.n + ' games</span><br>missed <b>' + C.fig(s.missed.rate, 'rate') + '</b> <span class="jb-dim">' + s.missed.n + ' games</span></td>';
  };

  // ── 1. Each deck's plan: its own gate, the split, its own win, its read's headline ──
  function plans(rows) {
    return '<section class="jb-panel jb-wide" id="gfFleetPlans"><h2>Each deck\'s plan <span class="jb-count">'
      + 'every deck on its own gate and its own win; the rows differ, so read across a line, not down a column</span></h2>'
      + '<table class="jb-table gf-fl-plans"><thead><tr><th>deck</th><th>its gate</th><th>the gate sets up the win</th><th>its win</th></tr></thead><tbody>'
      + groups(rows).map(function (g) {
          return '<tr class="gf-fl-group"><td colspan="4">' + esc(g.group) + ' <span class="jb-dim">· ' + g.rows.length + ' deck' + (g.rows.length === 1 ? '' : 's') + '</span></td></tr>'
            + g.rows.map(function (r) {
                if (r.absent) return '<tr data-gf-fleet-deck="' + esc(r.slug) + '"><td>' + link(r.slug) + '</td><td colspan="3" class="jb-dim">' + esc(r.absent) + '</td></tr>';
                const read = r.read || {};
                return '<tr data-gf-fleet-deck="' + esc(r.slug) + '"><td>' + link(r.slug) + '<div>' + chips(r) + '</div></td>'
                  + kpiCell(r.gate) + splitCell(r.gate) + kpiCell(r.win, true, r.routes) + '</tr>'
                  + (read.headline ? '<tr class="gf-fl-said"><td></td><td colspan="3">' + esc(read.headline) + '</td></tr>' : '');
              }).join('');
        }).join('')
      + '</tbody></table></section>';
  }

  // ── 2. One row across the decks: each deck's figure, and the row by turn ──
  function bench(doc) {
    const shared = doc.shared || [];
    if (!shared.length) return '';
    const n = (doc.rows || []).filter(function (r) { return !r.absent; }).length;
    let row = shared.find(function (s) { return s.row === state.row; }) || shared[0];
    state.row = row.row;
    const opt = function (s) { return '<option' + (s.row === row.row ? ' selected' : '') + ' value="' + esc(s.row) + '">' + esc(s.row) + '</option>'; };
    const all = shared.filter(function (s) { return Object.keys(s.cells).length === n; });
    const some = shared.filter(function (s) { return Object.keys(s.cells).length < n; });
    const picker = '<select class="gf-pick" id="gfBenchPick">'
      + '<optgroup label="every deck holds it">' + all.map(opt).join('') + '</optgroup>'
      + (some.length ? '<optgroup label="some decks hold it">' + some.map(function (s) {
          return opt(s).replace('</option>', ' (' + Object.keys(s.cells).length + ')</option>'); }).join('') + '</optgroup>' : '')
      + '</select>';
    const rate = row.unit === 'rate';
    let top = 0;
    Object.keys(row.cells).forEach(function (s) { const c = row.cells[s]; top = Math.max(top, c.ci95 ? c.ci95[1] : c.rate); });
    const sign = row.better_is === 'lower' ? 1 : -1;
    const live = (doc.rows || []).filter(function (r) { return !r.absent; });
    const table = groups(live).map(function (g) {
      const mine = g.rows.slice().sort(function (a, b) {
        const ca = row.cells[a.slug], cb = row.cells[b.slug];
        if (!ca || !cb) return ca ? -1 : cb ? 1 : 0;
        return sign * (ca.rate - cb.rate);
      });
      return '<tr class="gf-fl-group"><td colspan="3">' + esc(g.group) + '</td></tr>' + mine.map(function (r) {
        const c = row.cells[r.slug];
        const own = (r.profile_rows || []).indexOf(row.row) >= 0;
        return '<tr data-gf-bench-deck="' + esc(r.slug) + '"><td>' + link(r.slug) + (own ? ' <span class="jb-chip">in its profile</span>' : '') + '</td>'
          + '<td class="jb-forest-cell">' + (c ? C.dot(c, row.unit, rate ? 1 : top) : '<span class="jb-dim">not in its reading</span>') + '</td>'
          + '<td class="jb-dim">' + (c && c.n ? c.n : '–') + '</td></tr>';
      }).join('');
    }).join('');
    const per = row.series ? (doc.series || {})[row.series] || {} : {};
    const lines = Object.keys(per).sort().map(function (s) { return { id: s, label: s, points: per[s] }; });
    return '<section class="jb-panel jb-wide" id="gfBench"><h2>One row across the decks <span class="jb-count">'
      + 'each deck\'s own figure and interval, within its bracket; better first, and no rank or score</span></h2>'
      + '<div class="gf-fl-pickline">' + picker + ' <span class="jb-dim">' + esc(row.better_is) + ' is better · ' + esc(row.what || '') + '</span></div>'
      + '<div class="gf-fl-bench"><table class="jb-table"><thead><tr><th>deck</th><th>' + esc(row.row) + ', 95% interval</th><th>games</th></tr></thead><tbody>'
      + table + '</tbody></table>'
      + (row.series ? '<div class="gf-fl-ov">' + C.overlay(lines, { mark: row.turn, unit: row.unit }) + '</div>'
                    : '<p class="jb-dim gf-fl-ov">one figure a game: no turn to draw it by</p>')
      + '</div></section>';
  }

  // ── 3. Under pressure: each declared hit on the deck's own win (or gate) ──
  function pressure(rows) {
    const live = rows.filter(function (r) { return !r.absent; });
    const kinds = [{ kind: 'wipe', say: 'a wipe' }, { kind: 'commander_removal', say: 'commander removal' },
                   { kind: 'blockers', say: 'a blocker each turn' }];
    const ans = function (h, k) {
      if (!h.answered) return '';
      return '<div class="jb-dim" data-gf-fleet-answered>answered: ' + ['left', 'held'].map(function (m) {
        const a = h.answered[m];
        const c = a && a[state.on];
        return (m === 'left' ? 'from what was left ' : 'held up ')
          + (c && c.delta != null ? C.dfig(c.delta, c.champion, k && k.unit) : '–')
          + (a && a.share != null ? ' (' + C.fig(a.share, 'rate') + ')' : ''); }).join(' · ') + '</div>';
    };
    const cell = function (h, r) {
      if (!h) return '<td class="jb-dim">not declared</td>';
      const k = state.on === 'gate' ? r.gate : r.win, c = h[state.on];
      if (h.absent) return '<td class="jb-dim">' + esc(h.label) + ': ' + esc(h.absent) + '</td>';
      return '<td class="jb-forest-cell" data-gf-fleet-hit="' + esc(h.kind) + '"><div class="jb-dim">' + esc(h.label)
        + (h.stale ? ' <span class="jb-chip jb-stale">older model</span>' : '') + '</div>'
        + (c ? C.pair(c, k && k.unit) : '<span class="jb-dim">the run did not read it</span>')
        + (h.landed_share != null ? '<div class="jb-dim">landed in ' + C.fig(h.landed_share, 'rate') + ' of games</div>' : '') + ans(h, k) + '</td>';
    };
    const toggle = '<span class="gf-fl-on">read on <button class="jb-tab' + (state.on === 'win' ? ' is-on' : '') + '" data-gf-on="win">its win</button>'
      + '<button class="jb-tab' + (state.on === 'gate' ? ' is-on' : '') + '" data-gf-on="gate">its gate</button></span>';
    return '<section class="jb-panel jb-wide" id="gfFleetStress"><h2>Under pressure <span class="jb-count">'
      + 'one scripted hit on the same seeds, read on the deck\'s own row; unanswered unless it says answered, and each hit lands on its own turn</span></h2>'
      + toggle + '<table class="jb-table"><thead><tr><th>deck</th>'
      + kinds.map(function (k) { return '<th>' + esc(k.say) + '<br><span class="jb-dim">clean ○ against hit ●</span></th>'; }).join('')
      + '<th>its own hits</th></tr></thead><tbody>'
      + groups(live).map(function (g) {
          return '<tr class="gf-fl-group"><td colspan="' + (kinds.length + 2) + '">' + esc(g.group) + '</td></tr>' + g.rows.map(function (r) {
            const k = state.on === 'gate' ? r.gate : r.win;
            const own = r.hits.filter(function (h) { return !kinds.some(function (x) { return x.kind === h.kind; }); });
            return '<tr data-gf-fleet-deck="' + esc(r.slug) + '"><td>' + link(r.slug) + '<div class="jb-dim">on ' + esc(k ? (k.row || k.name) : '–') + '</div></td>'
              + kinds.map(function (x) { return cell(r.hits.find(function (h) { return h.kind === x.kind; }), r); }).join('')
              + (own.length ? '<td><table class="gf-fl-own"><tbody>' + own.map(function (h) { return '<tr>' + cell(h, r) + '</tr>'; }).join('') + '</tbody></table></td>'
                            : '<td class="jb-dim">none</td>') + '</tr>';
          }).join('');
        }).join('')
      + '</tbody></table></section>';
  }

  // ── 4. What every read left open, by what would settle it ──
  function open(rows) {
    const by = {};
    rows.forEach(function (r) {
      ((r.read || {}).open_questions || []).forEach(function (q) { (by[q.settled_by] = by[q.settled_by] || []).push({ slug: r.slug, q: q.question }); });
    });
    const keys = SETTLED.filter(function (k) { return by[k]; }).concat(Object.keys(by).filter(function (k) { return SETTLED.indexOf(k) < 0; }));
    if (!keys.length) return '';
    let total = 0;
    keys.forEach(function (k) { total += by[k].length; });
    return '<section class="jb-panel jb-wide" id="gfFleetOpen"><h2>Still open across the reads <span class="jb-count">' + total
      + ' questions, by what would settle them</span></h2><div class="gf-fl-open">'
      + keys.map(function (k) {
          return '<div data-gf-settled="' + esc(k) + '"><h3>' + esc(k) + ' <span class="jb-dim">· ' + esc(SETTLED_SAY[k] || '') + ' · ' + by[k].length + '</span></h3><ul>'
            + by[k].map(function (x) { return '<li>' + esc(x.q) + ' ' + link(x.slug) + '</li>'; }).join('') + '</ul></div>';
        }).join('') + '</div></section>';
  }

  function definitions(shared) {
    const items = (shared || []).filter(function (s) { return s.what; });
    if (!items.length) return '';
    return '<details class="jb-panel jb-wide" id="gfDefs"><summary>What each row counts <span class="jb-count">' + items.length + '</span></summary><dl>'
      + items.map(function (r) { return '<dt>' + esc(r.row) + '</dt><dd>' + esc(r.what) + '</dd>'; }).join('') + '</dl></details>';
  }

  function render(doc) {
    const rows = doc.rows || [];
    return plans(rows) + bench(doc) + pressure(rows) + open(rows) + definitions(doc.shared);
  }

  function header(doc) {
    const rows = (doc.rows || []).filter(function (r) { return !r.absent; });
    const count = function (f) { return rows.filter(f).length; };
    const old = count(function (r) { return r.reading && r.reading.stale_model; });
    const reviewed = count(function (r) { return r.read && r.read.reviewed && r.read.current; });
    return 'all decks · ' + rows.length + ' with a profile · '
      + (old ? '<span class="jb-chip jb-stale">' + old + ' read on an older model</span>' : 'every one read on the current model')
      + ' · ' + reviewed + ' of ' + rows.length + ' reads reviewed';
  }

  // The view's own controls; `redraw` re-renders from the document already held.
  function bind(redraw) {
    document.addEventListener('change', function (e) {
      if (e.target && e.target.id === 'gfBenchPick') { state.row = e.target.value; redraw(); }
    });
    document.addEventListener('click', function (e) {
      const b = e.target.closest && e.target.closest('[data-gf-on]');
      if (b) { state.on = b.getAttribute('data-gf-on'); redraw(); }
    });
    // A deck's line lights up while its row in the table is under the pointer.
    document.addEventListener('mouseover', function (e) {
      const tr = e.target.closest && e.target.closest('[data-gf-bench-deck]');
      const svg = document.querySelector('#gfBench .gf-ov');
      if (!svg) return;
      const id = tr ? tr.getAttribute('data-gf-bench-deck') : null;
      svg.classList.toggle('is-hl', !!id);
      svg.querySelectorAll('[data-gf-line]').forEach(function (el) { el.classList.toggle('is-on', el.getAttribute('data-gf-line') === id); });
    });
  }

  return { render: render, header: header, bind: bind, state: state };
})();
