/* THE BRANCH SCORECARD AND THE PILE (2026-12-14). The pilot: "does the net change have a
 * page, with stats cards etc visualized and reported with commentary? we need that".
 *
 * It renders what it is given and computes nothing: the cards are `branch_read.json`'s
 * findings (`manamap pilot branch-read --write`, rewritten by every `net-change --write`),
 * the charts are `net_change.json`'s rows, `curves` and `sets_up`, and the read is the
 * agent prose in `branch_read.json` with the state the file derives. A claim's read
 * ("as expected", "against", "no call") is the goldfish's reading of one row; the
 * instrument reports, a study decides. */
window.BranchRead = (function () {
  'use strict';
  var esc = function (v) {
    return String(v == null ? '' : v).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  };
  var card = function (name) { return window.Shell && Shell.cardLink ? Shell.cardLink(name) : esc(name); };
  var C = function () { return window.GfCharts; };
  var fig = function (v, unit) {
    if (v == null) return '–';
    return unit === 'rate' ? (100 * v).toFixed(1) + '%' : Number(v).toFixed(2);
  };
  var dfig = function (v, unit) {
    if (v == null) return '–';
    return (v > 0 ? '+' : '') + (unit === 'rate' ? (100 * v).toFixed(1) + ' pts' : Number(v).toFixed(2));
  };
  var pct = function (f) {
    if (f.champion == null || !f.champion || f.delta == null) return '';
    return ' (' + (f.delta > 0 ? '+' : '') + Math.round(100 * f.delta / Math.abs(f.champion)) + '%)';
  };
  var READ_CLASS = { 'as expected': 'br-yes', against: 'br-no', 'no call': 'br-quiet' };

  /* TWO LISTS BY TURN: the deck as it stands (dashed) and the branch (solid), each with
   * its own 95% band, the row's turn marked. Exactly the points the file holds. */
  function duo(series, o) {
    o = o || {};
    if (!series || !series.champion || !series.branch) return '';
    var W = o.w || 260, H = o.h || 92, padL = 30, padR = 8, padT = 6, padB = 14;
    var all = series.champion.concat(series.branch);
    var t0 = Infinity, t1 = -Infinity, top = 0;
    all.forEach(function (p) { t0 = Math.min(t0, p.turn); t1 = Math.max(t1, p.turn); top = Math.max(top, p.ci95 ? p.ci95[1] : p.rate, p.rate); });
    var rate = o.unit === 'rate';
    var yMax = rate ? Math.min(1, Math.max(0.05, top * 1.08)) : (top * 1.08 || 1);
    var x = function (t) { return padL + (t1 === t0 ? 0.5 : (t - t0) / (t1 - t0)) * (W - padL - padR); };
    var y = function (v) { return padT + (1 - Math.min(v, yMax) / yMax) * (H - padT - padB); };
    var out = '<svg class="br-duo" width="' + W + '" height="' + H + '" data-points="' + series.branch.length + '" role="img" aria-label="' + esc(o.label || 'by turn') + '">';
    [0, 0.5, 1].forEach(function (f) {
      var v = f * yMax;
      out += '<line class="gf-axis" x1="' + padL + '" x2="' + (W - padR) + '" y1="' + y(v).toFixed(1) + '" y2="' + y(v).toFixed(1) + '"/>'
        + '<text class="gf-tick" text-anchor="end" x="' + (padL - 4) + '" y="' + (y(v) + 3).toFixed(1) + '">' + esc(rate ? Math.round(100 * v) + '%' : v.toFixed(v < 10 ? 1 : 0)) + '</text>';
    });
    for (var t = t0; t <= t1; t++) {
      if (t === t0 || t === t1 || t === o.mark || (t1 - t0 <= 6)) {
        out += '<text class="gf-tick' + (t === o.mark ? ' gf-mark-t' : '') + '" text-anchor="middle" x="' + x(t).toFixed(1) + '" y="' + (H - 3) + '">T' + t + '</text>';
      }
    }
    if (o.mark != null) out += '<line class="br-mark" x1="' + x(o.mark).toFixed(1) + '" x2="' + x(o.mark).toFixed(1) + '" y1="' + padT + '" y2="' + (H - padB) + '"/>';
    [['champion', series.champion], ['branch', series.branch]].forEach(function (s) {
      var band = s[1].filter(function (p) { return p.ci95; });
      if (band.length > 1) {
        out += '<polygon class="br-band br-' + s[0] + '" points="' + band.map(function (p) { return x(p.turn).toFixed(1) + ',' + y(p.ci95[1]).toFixed(1); })
          .concat(band.slice().reverse().map(function (p) { return x(p.turn).toFixed(1) + ',' + y(p.ci95[0]).toFixed(1); })).join(' ') + '"/>';
      }
      out += '<polyline class="br-line br-' + s[0] + '" data-br-line="' + s[0] + '" points="' + s[1].map(function (p) { return x(p.turn).toFixed(1) + ',' + y(p.rate).toFixed(1); }).join(' ') + '"/>';
    });
    return out + '</svg>';
  }

  function legend() {
    return '<span class="br-legend"><span class="br-key br-champion"></span>as it stands <span class="br-key br-branch"></span>the branch</span>';
  }

  /* One stat card: what it is, the two figures, the change with its interval, the word,
   * and the row by turn when the file holds it. */
  function statCard(f, nc, o) {
    o = o || {};
    if (f.absent) {
      return '<div class="br-card br-absent" data-br-card="' + esc(f.id) + '"><div class="br-card-name">' + esc(o.title || f.name || f.row) + '</div>'
        + '<div class="br-card-row">' + esc(f.row || '') + '</div><p class="jb-dim">' + esc(f.absent) + '</p></div>';
    }
    var ci = f.ci95 || [];
    var word = o.word || f.verdict;
    var cls = o.cls || ({ better: 'br-yes', worse: 'br-no' }[f.verdict] || 'br-quiet');
    var series = f.series && nc && nc.curves ? nc.curves[f.series] : null;
    return '<div class="br-card ' + cls + (o.big ? ' br-big' : '') + '" data-br-card="' + esc(f.id) + '" title="' + esc(f.text) + '">'
      + '<div class="br-card-top"><span class="br-card-name">' + esc(o.title || f.name || f.row) + '</span><span class="br-word ' + cls + '">' + esc(word) + '</span></div>'
      + '<div class="br-card-row">' + esc(o.sub || f.row) + (f.better_is ? ' · ' + esc(f.better_is) + ' is better' : '') + '</div>'
      + '<div class="br-fig"><span class="br-was">' + fig(f.champion, f.unit) + '</span> → <b>' + fig(f.branch, f.unit) + '</b>'
      + '<span class="br-delta">' + dfig(f.delta, f.unit) + pct(f) + '</span></div>'
      + '<div class="br-ci jb-dim">95% on the change ' + dfig(ci[0], f.unit) + ' to ' + dfig(ci[1], f.unit) + '</div>'
      + (series ? duo(series, { unit: f.unit, mark: f.turn, w: o.big ? 300 : 232, h: o.big ? 104 : 80, label: f.row }) : '')
      + converts(f, nc)
      + '</div>';
  }

  /* A ROUTE'S CARD carries its win once set up (2026-12-14): the same route's
   * "route wins once set up" row, as the measurement holds it. */
  function converts(f, nc) {
    var pre = 'route set up: ';
    if (!f.row || f.row.indexOf(pre) !== 0 || !nc) return '';
    var want = 'route wins once set up: ' + f.row.slice(pre.length);
    var r = (nc.gates || []).filter(function (g) { return g.measure === want; })[0];
    if (!r) return '';
    var cls = { better: 'br-yes', worse: 'br-no' }[r.verdict] || 'br-quiet';
    return '<div class="br-conv" data-br-conv>then wins by this route by T10: <span class="br-mono">' + fig(r.champion, 'rate') + ' → <b>' + fig(r.branch, 'rate')
      + '</b></span> <span class="br-word ' + cls + '">' + esc(r.verdict === 'noise' ? 'no call' : r.verdict) + '</span></div>';
  }

  function bracketCard(f) {
    var down = f.deck_floor != null && f.floor < f.deck_floor;
    var ok = f.target == null || f.floor <= f.target;
    var cls = ok ? 'br-yes' : 'br-no';
    return '<div class="br-card ' + cls + '" data-br-card="' + esc(f.id) + '" title="' + esc(f.text) + '">'
      + '<div class="br-card-top"><span class="br-card-name">the bracket</span><span class="br-word ' + cls + '">' + (ok ? 'within target' : 'over target') + '</span></div>'
      + '<div class="br-card-row">floor, from the bracket engine · target ' + esc(f.target) + '</div>'
      + '<div class="br-fig"><span class="br-was">' + esc(f.deck_floor) + ' ' + esc(f.deck_floor_name || '') + '</span> → <b>' + esc(f.floor) + ' ' + esc(f.floor_name || '') + '</b>'
      + (down ? '<span class="br-delta">down ' + (f.deck_floor - f.floor) + '</span>' : '') + '</div>'
      + '<div class="br-ci jb-dim">Game Changers (' + (f.game_changers || []).length + '): ' + (f.game_changers || []).map(esc).join(', ')
      + ' · two-card infinites: ' + esc(f.two_card_infinites) + '</div></div>';
  }

  function said(text, byId, cites) {
    var tip = (cites || []).map(function (id) { return byId[id] && byId[id].text; }).filter(Boolean).join(' · ');
    return '<span' + (tip ? ' title="' + esc(tip) + '"' : '') + ' data-br-cites="' + esc((cites || []).join(' ')) + '">' + esc(text) + '</span>';
  }

  function theRead(br, slug, name, byId) {
    if (!br || !br.prose) {
      return '<div class="br-read br-read-none" id="brRead"><p class="jb-dim">No commentary written for this measurement yet. '
        + '<code>/branch-read ' + esc(slug) + ' ' + esc(name) + '</code> writes it (a reader and a skeptic: two agent runs, more if it is sent back).</p></div>';
    }
    var p = br.prose;
    var chip = br.state === 'reviewed' ? '<span class="jb-chip">reviewed</span>'
      : '<span class="jb-chip jb-stale" id="brReadState">' + esc(br.state) + '</span>';
    return '<section class="gf-read br-read" id="brRead"><p class="gf-read-head">' + said(p.headline, byId, p.headline_cites) + ' ' + chip + '</p>'
      + '<div class="gf-read-secs">' + (p.sections || []).map(function (x) {
          return '<div class="gf-read-sec" data-br-sec><h3>' + esc(x.title) + '</h3><p>' + said(x.body, byId, x.cites) + '</p></div>'; }).join('') + '</div>'
      + ((p.open_questions || []).length ? '<div class="gf-read-open"><h3>Still open</h3><ul>' + p.open_questions.map(function (q) {
          return '<li data-br-open>' + said(q.question, byId, q.cites) + ' <span class="jb-chip">' + esc(q.settled_by) + '</span></li>'; }).join('') + '</ul></div>' : '')
      + '<p class="jb-dim gf-read-by">Written by an agent over this branch\'s figures (hover a sentence for the figures it rests on); one instrument\'s reading, and a study decides.</p></section>';
  }

  /* EVERY ROW, WORSE TO BETTER: each row's paired difference with its 95% interval on its
   * own scale (zero in the middle), so the profile reads at a glance. */
  function everyRow(nc) {
    var rows = (nc.table || []).filter(function (r) { return r.delta != null; });
    var good = function (r) { return r.z == null ? 0 : (r.better_is === 'lower' ? -r.z : r.z); };
    rows.sort(function (a, b) { return good(a) - good(b); });
    return '<table class="br-rows" id="brRows"><thead><tr><th>row</th><th>as it stands → branch</th><th>the change, 95% interval</th><th>read</th></tr></thead><tbody>'
      + rows.map(function (r) {
        var unit = r.unit || (Math.abs(r.champion) <= 1 && Math.abs(r.branch) <= 1 ? 'rate' : 'mean');
        var ci = r.ci95_diff || [r.delta, r.delta];
        var span = Math.max(Math.abs(ci[0]), Math.abs(ci[1]), Math.abs(r.delta), 1e-9) * 1.15;
        var shown = r.better_is === 'lower' ? { delta: -r.delta, ci95_diff: [-ci[1], -ci[0]], verdict: r.verdict } : r;
        var cls = { better: 'br-yes', worse: 'br-no' }[r.verdict] || 'br-quiet';
        return '<tr data-br-row="' + esc(r.measure) + '"><td>' + esc(r.measure) + (r.better_is === 'lower' ? ' <span class="jb-dim">(lower is better)</span>' : '') + '</td>'
          + '<td class="br-mono">' + fig(r.champion, unit) + ' → ' + fig(r.branch, unit) + '</td>'
          + '<td class="jb-forest-cell">' + C().forest(shown, span, unit) + ' <span class="br-mono br-d ' + cls + '">' + dfig(r.delta, unit) + '</span> <span class="jb-dim br-mono">' + dfig(ci[0], unit) + ' to ' + dfig(ci[1], unit) + '</span></td>'
          + '<td><span class="br-word ' + cls + '">' + esc(r.verdict === 'noise' ? 'no call' : r.verdict) + '</span></td></tr>';
      }).join('') + '</tbody></table>'
      + '<p class="jb-dim br-note">Each row on its own scale, drawn so right is better. No call: smaller than this run can resolve, which is not the same as no change. Holm-corrected across the family.</p>';
  }

  function setsUp(fs) {
    var su = fs.filter(function (f) { return f.kind === 'sets_up'; });
    if (!su.length) return '';
    var last = su[su.length - 1];
    return '<div class="br-sets" id="brSets"><h3 class="br-h3">The gate and the win it sets up · ' + esc(last.win) + '</h3>'
      + '<div class="br-sets-pair"><div><div class="br-card-row">as it stands</div>' + C().funnel({ win: last.win, cleared: last.champion.cleared, missed: last.champion.missed }) + '</div>'
      + '<div><div class="br-card-row">the branch</div>' + C().funnel({ win: last.win, cleared: last.branch.cleared, missed: last.branch.missed }) + '</div></div>'
      + '<p class="jb-dim br-note">Each bar\'s length is its share of games; the filled part won by ' + esc(last.win.replace('killed by ', '')) + '. Two kinds of game, not an effect.</p></div>';
  }

  function coverage(fs) {
    var c = fs.filter(function (f) { return f.kind === 'coverage'; })[0];
    if (!c) return '';
    var blind = fs.filter(function (f) { return f.kind === 'blind_spot'; });
    return '<div class="br-cover" id="brCover"><b>What the goldfish could see:</b> ' + esc(c.seen) + ' of ' + esc(c.named) + ' cards that moved'
      + (c.dark.length ? ' · dark: ' + c.dark.map(card).join(', ') : '') + (c.invisible.length ? ' · invisible: ' + c.invisible.map(card).join(', ') : '')
      + (blind.length ? '<ul>' + blind.map(function (b) { return '<li>' + b.cards.map(card).join(', ') + ': <span class="jb-dim">' + esc(b.text.split(': ').slice(1).join(': ')) + '</span></li>'; }).join('') + '</ul>' : '')
      + '<p class="jb-dim br-note">No opponents, no blockers, no removal: the cards below are one instrument\'s reading of what it could see.</p></div>';
  }

  function scorecard(meta, nc, br, slug, name) {
    var hyp = (br && br.hypothesis) || meta.hypothesis;
    var head = '<section id="scorecard" class="br-score"><h2>The scorecard</h2>'
      + (hyp ? '<blockquote class="br-hyp"><span class="br-card-row">the hypothesis</span>' + esc(hyp) + '</blockquote>' : '');
    if (!nc) return '';
    if (!br || br.absent || !br.findings) {
      return head + '<p class="jb-dim">The measurement has no scorecard file yet: <code>manamap pilot branch-read ' + esc(slug) + ' --branch ' + esc(name) + ' --write</code>.</p>'
        + everyRow(nc) + '</section>';
    }
    var fs = br.findings, byId = {};
    // The prose's tooltips quote the findings it was written for, which differ once it is older.
    (br.state === 'written for an older reading' && br.prose_findings ? br.prose_findings : fs)
      .forEach(function (f) { byId[f.id] = f; });
    var stale = nc.decklist_sha256 && br.stamp && br.stamp.decklist_sha256 !== nc.decklist_sha256
      ? '<p class="jb-chip jb-stale">the scorecard was computed for another list; re-run <code>branch-read --write</code></p>' : '';
    var claims = fs.filter(function (f) { return f.kind === 'claim'; });
    var bracket = fs.filter(function (f) { return f.kind === 'bracket'; })[0];
    var kpis = fs.filter(function (f) { return f.kind === 'kpi'; });
    var rails = fs.filter(function (f) { return f.kind === 'guardrail'; });
    var claimRows = {};
    claims.forEach(function (f) { claimRows[f.row] = 1; });
    var out = head + stale + theRead(br, slug, name, byId);
    out += '<h3 class="br-h3">What the hypothesis says ' + legend() + '</h3><div class="br-grid" id="brClaims">'
      + (bracket ? bracketCard(bracket) : '')
      + (claims.length ? claims.map(function (f) {
          return statCard(f, nc, { title: f.name, word: f.read ? f.read : 'not read', cls: READ_CLASS[f.read] || 'br-quiet', sub: f.row + ' · expects ' + f.expect });
        }).join('') : '<p class="jb-dim">No claims on this hypothesis: <code>deck-branch ' + esc(slug) + ' hypothesis ' + esc(name) + ' --claim "NAME=ROW:better|hold|cost"</code>.</p>')
      + '</div>';
    var kp = kpis.filter(function (f) { return !claimRows[f.row]; });
    out += '<h3 class="br-h3">The deck\'s own KPIs</h3><div class="br-grid" id="brKpis">'
      + kpis.map(function (f) { return statCard(f, nc, { title: f.name, sub: f.tier + ' · ' + (f.row || ''), big: f.tier === 'primary' && kp.indexOf(f) >= 0 }); }).join('') + '</div>';
    out += '<h3 class="br-h3">Guardrails · ' + rails.filter(function (f) { return f.held === 'fell'; }).length + ' of ' + rails.length + ' fell</h3><div class="br-grid br-grid-small" id="brRails">'
      + rails.map(function (f) { return statCard(f, nc, { title: f.row, sub: 'guardrail', word: f.held || 'not read', cls: f.held === 'fell' ? 'br-no' : f.held ? 'br-yes' : 'br-quiet' }); }).join('') + '</div>';
    out += setsUp(fs);
    out += '<h3 class="br-h3">Every row, worse to better</h3>' + everyRow(nc);
    out += coverage(fs);
    return out + '</section>';
  }

  /* THE PILE: every card a hunt or the pilot put up for the hypothesis, by angle, with the
   * judge's call, the card it would replace, why, and whether it is in the list now. */
  function pile(meta) {
    var p = meta.pile || [];
    if (!p.length) return '';
    var ins = {};
    (meta.staged || []).forEach(function (s) { if (s && s['in']) ins[s['in']] = s.out; });
    var groups = {}, order = [];
    p.forEach(function (c) {
      var a = c.angle || 'unsorted';
      if (!groups[a]) { groups[a] = []; order.push(a); }
      groups[a].push(c);
    });
    var rank = { better: 0, situational: 1, worse: 2 };
    var n = function (v) { return p.filter(function (c) { return c.verdict === v; }).length; };
    return '<section id="pile" class="br-pile" data-note="' + p.length + ' cards · ' + n('better') + ' better · ' + Object.keys(ins).length + ' in the list"><h2>The pile</h2>'
      + '<p class="jb-dim">Cards put up for the hypothesis, each judged against the card it would replace. A card in the list now is marked; the rest are the next candidates.</p>'
      + order.map(function (a) {
        var cs = groups[a].slice().sort(function (x, y) { return (rank[x.verdict] == null ? 3 : rank[x.verdict]) - (rank[y.verdict] == null ? 3 : rank[y.verdict]); });
        return '<div class="br-angle"><h3 class="br-h3">' + esc(a) + ' <span class="jb-dim">' + cs.length + '</span></h3><ul>'
          + cs.map(function (c) {
            var inList = ins[c.name] !== undefined;
            return '<li class="br-pile-card" data-br-pile="' + esc(c.name) + '"><span class="br-word ' + ({ better: 'br-yes', worse: 'br-no' }[c.verdict] || 'br-quiet') + '">' + esc(c.verdict || 'unjudged') + '</span> '
              + card(c.name) + (c.against ? ' <span class="jb-dim">over</span> ' + card(c.against) : '')
              + (inList ? ' <span class="jb-chip br-in">in the list' + (ins[c.name] && ins[c.name] !== c.against ? ', for ' + esc(ins[c.name]) : '') + '</span>' : '')
              + (c.why ? '<div class="br-why">' + esc(c.why) + '</div>' : '') + '</li>';
          }).join('') + '</ul></div>';
      }).join('') + '</section>';
  }

  return { scorecard: scorecard, pile: pile, duo: duo };
})();
