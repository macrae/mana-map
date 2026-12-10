/* THE DIAGNOSTICS BOARD (roadmap Epic 8, 2026-12-09) — viz/jarvis.html, local only.
 *
 * One read, `/api/diagnostics` (src/manamap/diagnostics.py), polled every POLL_MS while
 * the tab is visible. This page COMPUTES NOTHING: every count, state and median is the
 * server's, so the board and `manamap pilot sla-report` / `findings` can never disagree.
 * The routes graph is drawn from `jarvis/routes.py` — the same table the skill's intent
 * table is rendered from and the routing tests run against.
 */
(function () {
  'use strict';

  const POLL_MS = 3000;
  let timer = null;
  let hoverRoute = null;
  let last = null;

  const esc = function (s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  };
  const absent = function (x) { return x && typeof x === 'object' && 'absent' in x; };
  const ago = function (t) {
    if (!t) return '';
    const s = Math.max(0, Date.now() / 1000 - t);
    if (s < 60) return Math.round(s) + ' s ago';
    if (s < 3600) return Math.round(s / 60) + ' min ago';
    if (s < 86400) return Math.round(s / 3600) + ' h ago';
    return Math.round(s / 86400) + ' d ago';
  };
  const dur = function (s) {
    if (s == null) return '';
    if (s < 90) return s.toFixed(s < 10 ? 1 : 0) + ' s';
    return Math.round(s / 60) + ' min';
  };

  // ── Jobs ────────────────────────────────────────────────────────────
  function jobHtml(j, depth) {
    const pct = j.total ? Math.min(100, Math.round(100 * (j.done || 0) / j.total)) : null;
    const count = j.total ? (j.done || 0) + '/' + j.total + (j.unit ? ' ' + esc(j.unit) : '') : '';
    return '<div class="jb-job jb-' + esc(j.state) + '" style="--depth:' + depth + '" data-job="' + esc(j.id) + '">'
      + '<span class="jb-state">' + esc(j.state) + '</span>'
      + '<span class="jb-label">' + esc(j.label) + '</span>'
      + (pct != null ? '<span class="jb-bar"><i style="width:' + pct + '%"></i></span>' : '')
      + '<span class="jb-dim">' + count + (j.failed ? ' · ' + j.failed + ' failed' : '')
      + ' · ' + dur(j.elapsed_s) + ' · ' + ago(j.updated_at) + '</span>'
      + (j.feeds && j.feeds.length ? '<span class="jb-dim"> → ' + j.feeds.map(esc).join(', ') + '</span>' : '')
      + '</div>'
      + j.children.map(function (c) { return jobHtml(c, depth + 1); }).join('');
  }

  function renderJobs(doc) {
    const el = document.getElementById('jbJobs');
    if (absent(doc)) { el.innerHTML = '<h2>Jobs</h2><p class="jb-dim">' + esc(doc.absent) + '</p>'; return; }
    const counts = Object.keys(doc.counts).sort().map(function (k) {
      return '<span class="jb-chip jb-' + esc(k) + '">' + doc.counts[k] + ' ' + esc(k) + '</span>'; }).join(' ');
    el.innerHTML = '<h2>Jobs <span class="jb-count">' + doc.n + '</span></h2>'
      + '<div class="jb-chips">' + counts + '</div>'
      + (doc.roots.length ? doc.roots.map(function (j) { return jobHtml(j, 0); }).join('')
                          : '<p class="jb-dim">No job in the last ten minutes.</p>');
  }

  // ── Findings ────────────────────────────────────────────────────────
  function renderFindings(doc) {
    const el = document.getElementById('jbFindings');
    if (absent(doc)) { el.innerHTML = '<h2>Findings</h2><p class="jb-dim">' + esc(doc.absent) + '</p>'; return; }
    el.innerHTML = '<h2>Findings <span class="jb-count">' + doc.open + ' open</span></h2>'
      + (doc.items.length ? doc.items.map(function (f) {
          return '<div class="jb-finding">' + (f.deck ? '<span class="jb-deck">' + esc(f.deck) + '</span> ' : '')
            + esc(f.text) + '<div class="jb-act">→ ' + esc(f.act) + '</div></div>'; }).join('')
        : '<p class="jb-dim">Nothing open.</p>');
  }

  // ── Routes, as a graph ──────────────────────────────────────────────
  /* Two columns: routes in the order `classify` tries them (the default last), the
   * agents they may spawn on the right. Hovering a route lights its edges and agents;
   * an agent is tinted by its SLA record (median within target, or over). */
  function renderRoutes(doc, sla) {
    const el = document.getElementById('jbRoutes');
    const routes = doc.nodes.filter(function (n) { return n.kind === 'route'; });
    const agents = doc.nodes.filter(function (n) { return n.kind === 'agent'; });
    const slaBy = {};
    if (Array.isArray(sla)) sla.forEach(function (s) { slaBy[s.agent] = s; });
    const rowH = 26, top = 30, W = 900, xR = 20, xA = 620, wR = 250, wA = 240;
    const H = top + Math.max(routes.length, agents.length) * rowH + 10;
    const yR = {}, yA = {};
    routes.forEach(function (r, i) { yR[r.id] = top + i * rowH; });
    const aStep = routes.length > 1 ? (routes.length * rowH) / Math.max(agents.length, 1) : rowH;
    agents.forEach(function (a, i) { yA[a.id] = top + i * Math.max(rowH, aStep); });
    const lit = function (e) { return hoverRoute && e.from === hoverRoute; };
    const litAgents = {};
    doc.edges.forEach(function (e) { if (lit(e)) litAgents[e.to] = true; });

    let svg = '<svg class="jb-dag" viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Jarvis routes and the agents they spawn">'
      + '<text class="jb-colhead" x="' + xR + '" y="16">ROUTE · TIER &lt; TARGET</text>'
      + '<text class="jb-colhead" x="' + xA + '" y="16">AGENT · MEDIAN / SLA</text>';
    doc.edges.forEach(function (e) {
      const y1 = yR[e.from] + 9, y2 = yA[e.to] + 9;
      const x1 = xR + wR, x2 = xA, mx = (x1 + x2) / 2;
      svg += '<path class="jb-edge' + (lit(e) ? ' is-lit' : '') + (hoverRoute && !lit(e) ? ' is-dim' : '')
        + '" d="M' + x1 + ',' + y1 + ' C' + mx + ',' + y1 + ' ' + mx + ',' + y2 + ' ' + x2 + ',' + y2 + '"/>';
    });
    routes.forEach(function (r) {
      const y = yR[r.id];
      svg += '<g class="jb-route jb-tier-' + esc(r.tier) + (hoverRoute === r.id ? ' is-lit' : '')
        + '" data-route="' + esc(r.id) + '"><rect x="' + xR + '" y="' + y + '" width="' + wR + '" height="19" rx="3"/>'
        + '<text x="' + (xR + 8) + '" y="' + (y + 13.5) + '">' + esc(r.key) + (r.default ? ' (default)' : '') + '</text>'
        + '<text class="jb-tier" x="' + (xR + wR - 8) + '" y="' + (y + 13.5) + '" text-anchor="end">'
        + esc(r.tier) + ' &lt; ' + r.target_s + ' s</text></g>';
    });
    agents.forEach(function (a) {
      const y = yA[a.id], s = slaBy[a.key];
      const over = s && s.sla_s && s.median_s > s.sla_s;
      const cls = !s ? 'jb-untimed' : over ? 'jb-over' : 'jb-within';
      svg += '<g class="jb-agent ' + cls + (litAgents[a.id] ? ' is-lit' : '') + '">'
        + '<rect x="' + xA + '" y="' + y + '" width="' + wA + '" height="19" rx="3"/>'
        + '<text x="' + (xA + 8) + '" y="' + (y + 13.5) + '">' + esc(a.key) + '</text>'
        + '<text class="jb-tier" x="' + (xA + wA - 8) + '" y="' + (y + 13.5) + '" text-anchor="end">'
        + (s ? s.median_s + ' / ' + (s.sla_s || '–') + ' s' : 'untimed') + '</text></g>';
    });
    svg += '</svg>';
    const nRoutes = routes.length, nAgents = agents.length;
    el.innerHTML = '<h2>Routes <span class="jb-count">' + nRoutes + ' routes · ' + nAgents + ' agents · '
      + doc.edges.length + ' edges</span></h2>'
      + '<p class="jb-dim">From <code>src/manamap/jarvis/routes.py</code>, in the order a question falls '
      + 'through. Hover a route to light the agents it may spawn. Agents are tinted by their timed runs: '
      + '<span class="jb-key jb-within">median within target</span> <span class="jb-key jb-over">over</span> '
      + '<span class="jb-key jb-untimed">untimed</span>.</p>' + svg;
  }

  // ── SLA and latency ─────────────────────────────────────────────────
  function renderSla(doc) {
    const el = document.getElementById('jbSla');
    if (absent(doc)) { el.innerHTML = '<h2>Agent SLAs</h2><p class="jb-dim">' + esc(doc.absent) + '</p>'; return; }
    el.innerHTML = '<h2>Agent SLAs</h2><table class="jb-table"><thead><tr><th>agent</th><th>runs</th>'
      + '<th>target</th><th>median</th><th>max</th><th>missed</th><th>last</th></tr></thead><tbody>'
      + doc.map(function (s) {
          const over = s.sla_s && s.median_s > s.sla_s;
          return '<tr class="' + (over ? 'jb-over' : '') + '"><td>' + esc(s.agent) + '</td><td>' + s.runs
            + '</td><td>' + (s.sla_s || '–') + ' s</td><td>' + s.median_s + ' s</td><td>' + s.max_s
            + ' s</td><td>' + s.missed + ' (' + Math.round(100 * s.missed / s.runs) + '%)</td><td class="jb-dim">'
            + esc(String(s.last || '').slice(0, 10)) + '</td></tr>'; }).join('')
      + '</tbody></table>';
  }

  function renderLatency(doc) {
    const el = document.getElementById('jbLatency');
    if (absent(doc)) { el.innerHTML = '<h2>First response</h2><p class="jb-dim">' + esc(doc.absent) + '</p>'; return; }
    el.innerHTML = '<h2>First response <span class="jb-count">' + doc.n + ' asks</span></h2>'
      + '<div class="jb-big"><b>' + doc.median_s + ' s</b> median · <b>' + doc.p90_s + ' s</b> p90</div>'
      + '<p class="jb-dim">' + doc.over + ' of ' + doc.n + ' (' + Math.round(100 * doc.over / doc.n)
      + '%) took longer than the first-response target. Submit to first chunk, logged by the job band.</p>';
  }

  // ── The loop ────────────────────────────────────────────────────────
  function render(doc) {
    last = doc;
    document.getElementById('jbBoard').hidden = false;
    document.getElementById('jbAbsent').hidden = true;
    document.getElementById('jbAt').textContent = 'live · refreshed ' + new Date(doc.at * 1000).toLocaleTimeString()
      + ' · every ' + POLL_MS / 1000 + ' s while this tab is open';
    renderJobs(doc.jobs);
    renderFindings(doc.findings);
    renderRoutes(doc.routes, doc.sla);
    renderSla(doc.sla);
    renderLatency(doc.latency);
  }

  function showAbsent(msg) {
    document.getElementById('jbBoard').hidden = true;
    const el = document.getElementById('jbAbsent');
    el.hidden = false;
    el.innerHTML = '<p><b>This board is local only.</b> It reads the jobs running on this machine and '
      + 'Jarvis\'s routes through <code>manamap serve</code>, and is never published.</p>'
      + '<p class="jb-dim">' + esc(msg) + '</p>';
    document.getElementById('jbAt').textContent = 'not connected';
  }

  function poll() {
    clearTimeout(timer);
    if (document.hidden) return;
    fetch('/api/diagnostics', { cache: 'no-store' })
      .then(function (r) { return r.json().then(function (d) { if (!r.ok || d.error) throw new Error(d.error || 'HTTP ' + r.status); return d.result; }); })
      .then(render)
      .catch(function (e) { if (!last) showAbsent(e.message); })
      .then(function () { timer = setTimeout(poll, POLL_MS); });
  }

  document.addEventListener('mouseover', function (e) {
    const g = e.target.closest && e.target.closest('.jb-route');
    const id = g ? g.getAttribute('data-route') : null;
    if (id !== hoverRoute) { hoverRoute = id; if (last) renderRoutes(last.routes, last.sla); }
  });
  document.addEventListener('visibilitychange', function () { if (!document.hidden) poll(); });

  Api.probe().then(function (ok) {
    if (!ok || !Api.has('diagnostics')) {
      showAbsent(ok ? 'this server predates the board — restart `manamap serve`'
                    : (Api.reason || 'no local server — run `manamap serve`'));
      return;
    }
    poll();
  });

  window.JarvisBoard = { get data() { return last; }, poll: poll };
})();
