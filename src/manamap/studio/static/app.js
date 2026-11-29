// The studio viewer: the whole set through card.js, filters, a detail pane, feedback.
(async function () {
  const $ = id => document.getElementById(id);
  let S = null, current = null;

  async function load() {
    S = await (await fetch('/api/set')).json();
    $('title').textContent = `Card Studio · ${S.set.slug} · ${S.set.count} cards`;
    S.verifyBy = {};
    (S.verify?.rows || []).forEach(r => { S.verifyBy[r.num] = r; });
    S.fbBy = {};
    S.feedback.forEach(f => { (S.fbBy[f.num] = S.fbBy[f.num] || []).push(f); });
  }

  function options(sel, values) {
    const have = new Set([...sel.options].map(o => o.value));
    [...new Set(values)].filter(Boolean).sort().forEach(v => {
      if (!have.has(v)) sel.add(new Option(v, v));
    });
  }

  const artOf = c => {
    const a = S.art[String(c.num)];
    return a && a.selected ? `/art/${a.selected}` : null;
  };
  const verifyBad = c => {
    const r = S.verifyBy[c.num];
    return r && (r.status !== 'match' || r.cost || r.game_changer);
  };
  const openFb = c => (S.fbBy[c.num] || []).filter(f => f.status !== 'done');

  function visible() {
    const g = $('f-group').value, t = $('f-tie').value, ty = $('f-type').value,
          fl = $('f-flag').value, q = $('f-q').value.toLowerCase();
    return S.set.cards.filter(c =>
      (!g || c.group === g) && (!t || c.tie === t) && (!ty || c.card_type === ty) &&
      (!fl || (fl === 'issues' && c.issues.length) || (fl === 'verify' && verifyBad(c)) ||
              (fl === 'feedback' && openFb(c).length) || (fl === 'noart' && !artOf(c))) &&
      (!q || [c.name, c.oracle, c.plays_as, c.art_direction, c.job, c.flavor].join(' ').toLowerCase().includes(q)));
  }

  function draw() {
    const grid = $('grid');
    grid.innerHTML = '';
    const cards = visible();
    $('count').textContent = `${cards.length} shown`;
    cards.forEach(c => {
      const cell = document.createElement('div');
      cell.className = 'cell' + (current === c.num ? ' sel' : '');
      const el = MCard.renderCard(c, { width: 252, art: artOf(c) });
      cell.appendChild(el);
      const warn = c.issues.length + (verifyBad(c) ? 1 : 0);
      if (warn) cell.insertAdjacentHTML('beforeend', `<span class="badge" title="issues">${warn}</span>`);
      const fb = openFb(c).length;
      if (fb) cell.insertAdjacentHTML('beforeend', `<span class="badge fb" title="open feedback">${fb}</span>`);
      cell.onclick = () => { current = c.num; draw(); detail(c); };
      grid.appendChild(cell);
      MCard.fitText(el);
    });
  }

  const esc = t => String(t ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;');

  function detail(c) {
    const d = $('detail');
    const v = S.verifyBy[c.num];
    const a = S.art[String(c.num)];
    const field = (k, label) => c[k] ? `<dt>${label}</dt><dd>${esc(c[k])}</dd>` : '';
    d.innerHTML = `
      <div class="big"></div>
      <h2>#${c.num} ${esc(c.name)}</h2>
      <div class="meta">${esc(c.group)}${c.plays_as ? ' · plays as <b>' + esc(c.plays_as) + '</b>' : ''} · ${esc(c.tie)}${c.game_changer ? ' · Game Changer' : ''}</div>
      ${c.issues.length ? `<div class="warn">${c.issues.map(esc).join('<br>')}</div>` : ''}
      ${v && v.status !== 'match' ? `<div class="warn diff"><b>Text differs from ${esc(c.plays_as)}</b><br>
          <dt>CSV</dt><dd>${esc(v.csv)}</dd><dt>Real card (renamed)</dt><dd>${esc(v.proposed)}</dd></div>` : ''}
      ${v && v.cost ? `<div class="warn">Cost ${esc(v.cost.csv)} vs real ${esc(v.cost.real)}</div>` : ''}
      ${v && v.game_changer ? `<div class="warn">Game Changer: CSV ${v.game_changer.csv}, real ${v.game_changer.real}</div>` : ''}
      <dl>
        ${field('job', 'Deck job')}${field('plain', 'In plain English')}${field('art_direction', 'Art direction')}
        ${field('inspired_by', 'Inspired by')}${field('notes', 'Design notes')}${field('text_source', 'Text source')}
      </dl>
      ${a && a.candidates.length ? `<dt>Art candidates</dt><div class="cands">${a.candidates.map(f =>
          `<img src="/art/${esc(f)}" data-f="${esc(f)}" class="${f === a.selected ? 'on' : ''}" title="${esc(f)}">`).join('')}</div>` : ''}
      <dt>Feedback</dt>
      ${(S.fbBy[c.num] || []).map(f => `<div class="fbitem ${f.status === 'done' ? 'done' : ''}"><small>${esc(f.ts)} · ${esc(f.kind)} · ${esc(f.status)}</small><br>${esc(f.text)}</div>`).join('')}
      <p><select id="fb-kind">
        <option value="text">Rules text / ability</option><option value="art">Art direction</option>
        <option value="name">Name / flavor</option><option value="power">Power / tuning</option><option value="note">Other</option>
      </select></p>
      <textarea id="fb-text" placeholder="What should change on this card?"></textarea>
      <p><button id="fb-send">Save feedback</button> <span id="fb-ok" style="color:#7c7"></span></p>`;
    const big = MCard.renderCard(c, { width: 380, art: artOf(c) });
    d.querySelector('.big').appendChild(big);
    MCard.fitText(big);
    d.querySelectorAll('.cands img').forEach(img => img.onclick = async () => {
      await fetch('/api/select-art', { method: 'POST', body: JSON.stringify({ num: c.num, file: img.dataset.f }) });
      await load(); draw(); detail(c);
    });
    $('fb-send').onclick = async () => {
      const text = $('fb-text').value.trim();
      if (!text) return;
      const r = await fetch('/api/feedback', { method: 'POST',
        body: JSON.stringify({ num: c.num, kind: $('fb-kind').value, text }) });
      if (r.ok) { await load(); draw(); detail(c); $('fb-ok').textContent = 'Saved'; }
    };
  }

  await load();
  options($('f-group'), S.set.cards.map(c => c.group));
  options($('f-tie'), S.set.cards.map(c => c.tie));
  options($('f-type'), S.set.cards.map(c => c.card_type));
  ['f-group', 'f-tie', 'f-type', 'f-flag'].forEach(id => $(id).onchange = draw);
  $('f-q').oninput = draw;
  await document.fonts.ready;
  draw();
})();
