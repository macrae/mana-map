/* GOLDFISH CHARTS (2026-12-12): the three small SVG marks the goldfish page and the
 * Jarvis board's panel share. Each draws exactly the figures it is handed: a point with
 * its interval, a by-turn line with its interval band, two points joined. Nothing here
 * computes a statistic. */
window.GfCharts = (function () {
  'use strict';
  const esc = function (s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  };
  /* A share prints as a percentage, a mean as a number. `unit` is the registry's
   * ("rate" | "mean"); without one, a value under 1.5 is read as a share. */
  const isRate = function (v, unit) { return unit ? unit === 'rate' : Math.abs(v) < 1.5; };
  const fig = function (v, unit) {
    if (v == null) return '–';
    return isRate(v, unit) ? (100 * v).toFixed(1) + '%' : v.toFixed(2);
  };
  const dfig = function (v, ref, unit) {
    if (v == null) return '–';
    return (v > 0 ? '+' : '') + (isRate(ref == null ? v : ref, unit) ? (100 * v).toFixed(1) + ' pts' : v.toFixed(2));
  };

  /* One run on one row: zero at the centre, the 95% interval as a line, the paired
   * difference as a dot. `span` is the column's half-width in the row's own units. */
  function forest(r, span, unit) {
    const W = 150, H = 14, x = function (v) { return W / 2 + (v / span) * (W / 2 - 4); };
    if (!r || r.delta == null) return '<span class="jb-dim">not read</span>';
    const ci = r.ci95_diff || [r.delta, r.delta];
    return '<svg class="jb-forest jb-' + esc(r.verdict || 'noise') + '" width="' + W + '" height="' + H + '">'
      + '<line class="jb-zero" x1="' + W / 2 + '" x2="' + W / 2 + '" y1="0" y2="' + H + '"/>'
      + '<line class="jb-ci" x1="' + x(ci[0]).toFixed(1) + '" x2="' + x(ci[1]).toFixed(1) + '" y1="' + H / 2 + '" y2="' + H / 2 + '"/>'
      + '<circle cx="' + x(r.delta).toFixed(1) + '" cy="' + H / 2 + '" r="3"/></svg>'
      + '<span class="jb-lift jb-' + esc(r.verdict || 'noise') + '">' + dfig(r.delta, r.champion, unit) + '</span>';
  }

  /* A row by turn: `points` = [{turn, rate, ci95}], the line through every turn the
   * server sent, its interval as a band, the row's own turn marked. `o.spark` draws the
   * line alone, small, for a table cell. A share is drawn on 0..100%. */
  function curve(points, o) {
    o = o || {};
    if (!points || !points.length) return '';
    const W = o.spark ? 90 : (o.big ? 420 : 240), H = o.spark ? 18 : (o.big ? 120 : 84);
    const padL = o.spark ? 1 : 4, padR = o.spark ? 1 : 30, padT = o.spark ? 2 : 6, padB = o.spark ? 2 : 14;
    const turns = points.map(function (p) { return +p.turn; });
    const t0 = Math.min.apply(null, turns), t1 = Math.max.apply(null, turns);
    let top = 0;
    points.forEach(function (p) { top = Math.max(top, p.rate, p.ci95 ? p.ci95[1] : 0); });
    const rate = o.unit ? o.unit === 'rate' : top <= 1;
    const yMax = rate ? 1 : (top || 1);
    const x = function (t) { return padL + (t1 === t0 ? 0.5 : (t - t0) / (t1 - t0)) * (W - padL - padR); };
    const y = function (v) { return padT + (1 - Math.min(v, yMax) / yMax) * (H - padT - padB); };
    const xy = function (t, v) { return x(t).toFixed(1) + ',' + y(v).toFixed(1); };
    const line = points.map(function (p) { return xy(+p.turn, p.rate); }).join(' ');
    let out = '<svg class="gf-curve' + (o.spark ? ' gf-spark' : '') + '" width="' + W + '" height="' + H
      + '" data-points="' + points.length + '">';
    if (!o.spark) {
      const band = points.filter(function (p) { return p.ci95; });
      if (band.length > 1) {
        out += '<polygon class="gf-band" points="'
          + band.map(function (p) { return xy(+p.turn, p.ci95[1]); }).join(' ') + ' '
          + band.slice().reverse().map(function (p) { return xy(+p.turn, p.ci95[0]); }).join(' ') + '"/>';
      }
      out += '<line class="gf-axis" x1="' + padL + '" x2="' + (W - padR) + '" y1="' + (H - padB) + '" y2="' + (H - padB) + '"/>';
      // The end ticks give way to the marked turn's own label when they would collide.
      const far = function (t) { return o.mark == null || Math.abs(x(t) - x(+o.mark)) > 22; };
      out += (far(t0) ? '<text class="gf-tick" x="' + x(t0) + '" y="' + (H - 2) + '">T' + t0 + '</text>' : '')
        + (far(t1) ? '<text class="gf-tick" text-anchor="end" x="' + x(t1) + '" y="' + (H - 2) + '">T' + t1 + '</text>' : '');
    }
    out += '<polyline class="gf-line" points="' + line + '"/>';
    const at = points.find(function (p) { return o.mark != null && +p.turn === +o.mark; });
    if (at) {
      out += '<circle class="gf-mark" cx="' + x(+at.turn).toFixed(1) + '" cy="' + y(at.rate).toFixed(1) + '" r="' + (o.spark ? 2 : 3.2) + '"/>';
      if (!o.spark) {
        out += '<text class="gf-tick gf-mark-t" text-anchor="middle" x="' + x(+at.turn).toFixed(1) + '" y="' + (H - 2) + '">T' + at.turn + '</text>';
      }
    }
    if (!o.spark) {
      const last = points[points.length - 1];
      out += '<text class="gf-tick" x="' + (W - padR + 3) + '" y="' + (y(last.rate) + 3).toFixed(1) + '">' + fig(last.rate, rate ? 'rate' : 'mean') + '</text>';
    }
    return out + '</svg>';
  }

  /* Clean against hit on one row: both on the row's own scale (a share on 0..100%),
   * joined; the hollow dot is the clean list, the filled one the list under the hit. */
  function pair(r, unit, top) {
    if (!r || r.delta == null) return '<span class="jb-dim">not read</span>';
    const W = 150, H = 14;
    const rate = isRate(Math.max(r.champion, r.branch), unit);
    const max = rate ? 1 : (top || Math.max(r.champion, r.branch) || 1);
    const x = function (v) { return 4 + (Math.min(v, max) / max) * (W - 8); };
    return '<svg class="gf-pair jb-' + esc(r.verdict || 'noise') + '" width="' + W + '" height="' + H + '">'
      + '<line class="gf-axis" x1="4" x2="' + (W - 4) + '" y1="' + H / 2 + '" y2="' + H / 2 + '"/>'
      + '<line class="jb-ci" x1="' + x(r.champion).toFixed(1) + '" x2="' + x(r.branch).toFixed(1) + '" y1="' + H / 2 + '" y2="' + H / 2 + '"/>'
      + '<circle class="gf-clean" cx="' + x(r.champion).toFixed(1) + '" cy="' + H / 2 + '" r="3"/>'
      + '<circle cx="' + x(r.branch).toFixed(1) + '" cy="' + H / 2 + '" r="3"/></svg>'
      + '<span class="gf-pair-say">' + fig(r.champion, rate ? 'rate' : 'mean') + ' → <b class="jb-lift jb-' + esc(r.verdict || 'noise') + '">'
      + fig(r.branch, rate ? 'rate' : 'mean') + '</b></span>';
  }

  /* One figure with its interval on the row's own scale (a share on 0..100%, a mean on
   * 0..`top`): for a column of the same row read at different times. */
  function dot(c, unit, top) {
    if (!c || c.rate == null) return '<span class="jb-dim">not read</span>';
    const W = 150, H = 14, rate = isRate(c.rate, unit), max = rate ? 1 : (top || c.rate || 1);
    const x = function (v) { return 4 + (Math.min(v, max) / max) * (W - 8); };
    const ci = c.ci95 || [c.rate, c.rate];
    return '<svg class="gf-dot" width="' + W + '" height="' + H + '">'
      + '<line class="gf-axis" x1="4" x2="' + (W - 4) + '" y1="' + H / 2 + '" y2="' + H / 2 + '"/>'
      + '<line class="jb-ci" x1="' + x(ci[0]).toFixed(1) + '" x2="' + x(ci[1]).toFixed(1) + '" y1="' + H / 2 + '" y2="' + H / 2 + '"/>'
      + '<circle cx="' + x(c.rate).toFixed(1) + '" cy="' + H / 2 + '" r="3"/></svg>'
      + '<span class="gf-pair-say"><b>' + fig(c.rate, rate ? 'rate' : 'mean') + '</b> <span class="jb-dim">' + fig(ci[0], rate ? 'rate' : 'mean')
      + ' to ' + fig(ci[1], rate ? 'rate' : 'mean') + '</span></span>';
  }

  /* The gate and the win it sets up: two bars, one for the games that cleared the gate
   * and one for those that missed it. Each bar's LENGTH is its share of all games; the
   * filled part is the share of those games that went on to win. `s` = {win, cleared,
   * missed}, each a cell {rate, ci95, n}. Nothing is computed but the two shares of n. */
  function funnel(s) {
    if (!s || !s.cleared || !s.missed) return '';
    const total = s.cleared.n + s.missed.n;
    if (!total) return '';
    const W = 300, H = 14, gap = 20;
    const row = function (label, c, i) {
      const share = c.n / total, w = share * W, y = i * (H + gap) + 12;
      return '<text class="gf-tick gf-fun-label" x="0" y="' + (y - 3) + '">' + esc(label) + ' · ' + fig(share, 'rate') + ' of games</text>'
        + '<rect class="gf-fun-all" data-gf-fun="' + esc(label) + '" x="0" y="' + y + '" width="' + w.toFixed(1) + '" height="' + H + '"/>'
        + '<rect class="gf-fun-win" x="0" y="' + y + '" width="' + (w * c.rate).toFixed(1) + '" height="' + H + '"/>'
        + '<text class="gf-fun-say" x="' + (w + 6).toFixed(1) + '" y="' + (y + H - 3) + '">' + fig(c.rate, 'rate') + '</text>';
    };
    return '<svg class="gf-funnel" width="' + (W + 50) + '" height="' + (2 * (H + gap) + 2) + '" role="img" aria-label="'
      + esc(s.win) + ' when the gate was cleared and when it was missed">' + row('cleared', s.cleared, 0) + row('missed', s.missed, 1) + '</svg>';
  }

  /* One row by turn for several decks (2026-12-13): `lines` = [{id, label, points}], each
   * the line through every turn the server sent for that deck, all on one scale (a share
   * on 0..100%). No bands: eight overlapping bands read as fog; each deck's interval is in
   * the table beside it. The row's own turn is a vertical rule; each line is labelled at
   * its last point; `data-gf-line` lets the table beside it light one line up. */
  function overlay(lines, o) {
    o = o || {};
    lines = (lines || []).filter(function (l) { return l.points && l.points.length > 1; });
    if (!lines.length) return '<p class="jb-dim">no deck holds this row by turn</p>';
    const W = 560, H = 220, padL = 34, padR = 128, padT = 8, padB = 18;
    let t0 = Infinity, t1 = -Infinity, top = 0;
    lines.forEach(function (l) {
      l.points.forEach(function (p) { t0 = Math.min(t0, +p.turn); t1 = Math.max(t1, +p.turn); top = Math.max(top, p.rate); });
    });
    const rate = o.unit ? o.unit === 'rate' : top <= 1;
    const yMax = rate ? 1 : (top || 1);
    const x = function (t) { return padL + (t1 === t0 ? 0.5 : (t - t0) / (t1 - t0)) * (W - padL - padR); };
    const y = function (v) { return padT + (1 - Math.min(v, yMax) / yMax) * (H - padT - padB); };
    let out = '<svg class="gf-ov" width="' + W + '" height="' + H + '" data-lines="' + lines.length + '">';
    [0, 0.5, 1].forEach(function (f) {
      const v = f * yMax;
      out += '<line class="gf-grid" x1="' + padL + '" x2="' + (W - padR) + '" y1="' + y(v).toFixed(1) + '" y2="' + y(v).toFixed(1) + '"/>'
        + '<text class="gf-tick" text-anchor="end" x="' + (padL - 4) + '" y="' + (y(v) + 3).toFixed(1) + '">' + fig(v, rate ? 'rate' : 'mean').replace('.0%', '%') + '</text>';
    });
    for (let t = t0; t <= t1; t++) {
      out += '<text class="gf-tick' + (o.mark != null && +o.mark === t ? ' gf-mark-t' : '') + '" text-anchor="middle" x="' + x(t).toFixed(1) + '" y="' + (H - 4) + '">T' + t + '</text>';
    }
    if (o.mark != null) {
      out += '<line class="gf-mark-rule" x1="' + x(+o.mark).toFixed(1) + '" x2="' + x(+o.mark).toFixed(1) + '" y1="' + padT + '" y2="' + (H - padB) + '"/>';
    }
    // Labels at the right edge, nudged apart so two decks ending close do not overprint.
    const ends = lines.map(function (l) { const p = l.points[l.points.length - 1]; return { id: l.id, label: l.label, v: p.rate, y: y(p.rate) }; })
      .sort(function (a, b) { return a.y - b.y; });
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 11);
    lines.forEach(function (l) {
      out += '<polyline class="gf-ov-line" data-gf-line="' + esc(l.id) + '" points="'
        + l.points.map(function (p) { return x(+p.turn).toFixed(1) + ',' + y(p.rate).toFixed(1); }).join(' ') + '"/>';
    });
    ends.forEach(function (e) {
      out += '<text class="gf-ov-label" data-gf-line="' + esc(e.id) + '" x="' + (W - padR + 6) + '" y="' + (e.y + 3).toFixed(1) + '">'
        + esc(e.label) + ' ' + fig(e.v, rate ? 'rate' : 'mean') + '</text>';
    });
    return out + '</svg>';
  }

  // The kill by route at one turn (2026-12-13): "killed by T8 — in combat 75.7% · outside
  // combat 9.4% · a combo or own clock 0.0%". The rows come from the server in that order.
  function routes(rows) {
    const got = (rows || []).filter(function (r) { return r && !r.absent && r.rate != null; });
    if (!got.length) return '';
    const head = String(got[0].row).split(':')[0];
    return '<span class="gf-routes" data-gf-routes>' + esc(head) + ' — ' + got.map(function (r) {
      return esc(String(r.row).split(': ')[1] || r.row) + ' <b>' + fig(r.rate, 'rate') + '</b>'; }).join(' · ') + '</span>';
  }

  return { esc: esc, fig: fig, dfig: dfig, forest: forest, curve: curve, pair: pair, dot: dot, funnel: funnel, overlay: overlay, routes: routes };
})();
