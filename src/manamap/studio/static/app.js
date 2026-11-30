// The studio viewer: the whole set through card.js, filters, a card pane (read, edit,
// feedback, prototypes, art picks) and a deck pane (stats, deck notes, history).
(async function () {
  const $ = id => document.getElementById(id);
  // THE HOUSE FRAME (Sean, 2026-11-29: "A is my choice"). ?frame=classic|showcase|none to compare.
  const FRAME = (new URLSearchParams(location.search).get('frame') || 'modern').replace('none', '') || undefined;
  const esc = t => String(t ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/"/g, '&quot;');
  const post = (url, body) => fetch(url, { method: 'POST', body: JSON.stringify(body) });
  let S = null, current = null, editing = false;

  async function load() {
    S = await (await fetch('/api/set')).json();
    $('title').textContent = `Card Studio · ${S.set.slug} · ${S.set.count} cards`;
    S.verifyBy = {};
    (S.verify?.rows || []).forEach(r => { S.verifyBy[r.num] = r; });
    S.fbBy = {};
    S.feedback.forEach(f => { const k = f.num ?? 'deck'; (S.fbBy[k] = S.fbBy[k] || []).push(f); });
  }

  function options(sel, values) {
    const have = new Set([...sel.options].map(o => o.value));
    [...new Set(values)].filter(Boolean).sort().forEach(v => { if (!have.has(v)) sel.add(new Option(v, v)); });
  }

  const artOf = c => { const a = S.art[String(c.num)]; return a && a.selected ? `/art/${a.selected}` : null; };
  const verifyBad = c => { const r = S.verifyBy[c.num]; return r && (r.status === 'differs' || r.cost || r.game_changer); };
  const openFb = k => (S.fbBy[k] || []).filter(f => f.status !== 'done');

  function visible() {
    const g = $('f-group').value, t = $('f-tie').value, ty = $('f-type').value,
          fl = $('f-flag').value, q = $('f-q').value.toLowerCase();
    return S.set.cards.filter(c =>
      (!g || c.group === g) && (!t || c.tie === t) && (!ty || c.card_type === ty) &&
      (!fl || (fl === 'issues' && c.issues.length) || (fl === 'verify' && verifyBad(c)) ||
              (fl === 'feedback' && openFb(c.num).length) || (fl === 'noart' && !artOf(c))) &&
      (!q || [c.name, c.oracle, c.plays_as, c.art_direction, c.job, c.flavor, c.type_line].join(' ').toLowerCase().includes(q)));
  }

  function draw() {
    if (flavorMode) return;
    const grid = $('grid');
    grid.innerHTML = '';
    const cards = visible();
    $('count').textContent = `${cards.length} shown`;
    $('deck-btn').textContent = `Deck notes (${openFb('deck').length})`;
    cards.forEach(c => {
      const cell = document.createElement('div');
      cell.className = 'cell' + (current === c.num ? ' sel' : '');
      // A card with a polished final shows THE FINAL (what will print), badged; else the live render.
      const fin = finalOf(c);
      const el = fin ? finalImg(fin, 252) : MCard.renderCard(c, { width: 252, art: artOf(c), frame: FRAME });
      cell.appendChild(el);
      if (fin) cell.insertAdjacentHTML('beforeend', `<span class="badge final" title="the polished final">final${finalApproved(c) ? ' ✓' : ''}</span>`);
      const warn = c.issues.length + (verifyBad(c) ? 1 : 0);
      if (warn) cell.insertAdjacentHTML('beforeend', `<span class="badge" title="${esc(c.issues.join('; '))}">${warn}</span>`);
      const fb = openFb(c.num).length;
      if (fb) cell.insertAdjacentHTML('beforeend', `<span class="badge fb" title="open feedback">${fb}</span>`);
      cell.onclick = () => { current = c.num; editing = false; draw(); detail(c); };
      grid.appendChild(cell);
    });
    // Fit after the grid has laid out: measured mid-build, a name can read as fitting.
    requestAnimationFrame(() => grid.querySelectorAll('.mcard').forEach(MCard.fitText));
  }

  function feedbackBlock(key) {
    return `${(S.fbBy[key] || []).map(f => `
      <div class="fbitem ${f.status === 'done' ? 'done' : ''}"><small>${esc(f.ts)} · ${esc(f.kind)} ·
        <a href="#" class="fbtoggle" data-ts="${esc(f.ts)}" data-status="${f.status === 'done' ? 'open' : 'done'}">${f.status === 'done' ? 'done ↺' : 'mark done'}</a></small><br>${esc(f.text)}</div>`).join('')}
      <p><select id="fb-kind">
        <option value="text">Rules text / ability</option><option value="art">Art direction</option>
        <option value="name">Name / flavor</option><option value="power">Power / tuning</option>
        <option value="swap">Swap this card</option><option value="note">Other</option>
      </select></p>
      <textarea id="fb-text" placeholder="${key === 'deck' ? 'Notes on the whole deck…' : 'What should change on this card?'}"></textarea>
      <p><button id="fb-send">Save feedback</button> <span id="fb-ok" class="ok"></span></p>`;
  }

  function wireFeedback(key, refresh) {
    document.querySelectorAll('.fbtoggle').forEach(a => a.onclick = async e => {
      e.preventDefault();
      await post('/api/feedback-status', { ts: a.dataset.ts, num: key === 'deck' ? null : key, status: a.dataset.status });
      await load(); draw(); refresh();
    });
    $('fb-send').onclick = async () => {
      const text = $('fb-text').value.trim();
      if (!text) return;
      const r = await post('/api/feedback', { num: key === 'deck' ? null : key, kind: $('fb-kind').value, text });
      if (r.ok) { await load(); draw(); refresh(); $('fb-ok').textContent = 'Saved'; }
    };
  }

  const FIELDS = [
    ['name', 'Name'], ['mana_cost', 'Mana cost ({2}{W}{U})'], ['mv', 'Mana value'],
    ['supertype', 'Supertype'], ['card_type', 'Card type'], ['subtype', 'Subtype'], ['pt', 'P/T'],
    ['rarity', 'Rarity'], ['colors', 'Colors (WUBRG / Colorless)'], ['identity', 'Color identity'],
    ['oracle', 'Rules text', 6], ['flavor', 'Flavor text', 2], ['plain', 'In plain English', 3],
    ['art_direction', 'Art direction', 5], ['job', 'Deck job'], ['tie', 'Family tie'],
    ['plays_as', 'Plays as (real card)'], ['inspired_by', 'Inspired by', 2], ['notes', 'Design notes', 4],
  ];

  function editForm(c) {
    return `<div class="edit">${FIELDS.map(([k, label, rows]) => `<label>${label}${rows
      ? `<textarea data-k="${k}" rows="${rows}">${esc(c[k])}</textarea>`
      : `<input data-k="${k}" value="${esc(c[k])}">`}</label>`).join('')}
      <label>Why (goes in the history)<input id="ed-why" placeholder="e.g. Levi wants a dragon kick"></label>
      <p><button id="ed-save">Save card</button> <button id="ed-cancel" class="ghost">Cancel</button> <span id="ed-ok" class="ok"></span></p></div>`;
  }

  // The card's nearest REAL cards in CardBERT space (studio neighbors), art first.
  function nearBlock(c) {
    const near = (S.neighbors || {})[String(c.num)] || [];
    if (!near.length) return '';
    return `<dt>Closest real cards (CardBERT)</dt><div class="near">${near.map(n => `
      <a href="${esc(n.scryfall)}" target="_blank" title="${esc(n.name)} — ${esc(n.artist || '')}${n.set ? ', ' + esc(n.set) : ''}">
        ${n.art ? `<img src="${esc(n.art)}" loading="lazy">` : '<span class="noart"></span>'}
        <span>${esc(n.name)}<br><small>${n.cosine.toFixed(2)}${n.artist ? ' · ' + esc(n.artist) : ''}</small></span></a>`).join('')}</div>`;
  }

  function detail(c) {
    const d = $('detail');
    const v = S.verifyBy[c.num];
    const a = S.art[String(c.num)];
    const protos = S.prototypes[String(c.num)] || [];
    const field = (k, label) => c[k] ? `<dt>${label}</dt><dd>${esc(c[k])}</dd>` : '';
    d.innerHTML = `
      <div class="big"></div>
      <h2>#${c.num} ${esc(c.name)} <button id="ed-open" class="ghost small">${editing ? 'Editing…' : 'Edit card'}</button></h2>
      <div class="meta">${esc(c.group)}${c.plays_as ? ' · plays as <b>' + esc(c.plays_as) + '</b>' : ''} · ${esc(c.tie)}${c.game_changer ? ' · Game Changer' : ''}</div>
      ${c.issues.length ? `<div class="warn">${c.issues.map(esc).join('<br>')}</div>` : ''}
      ${v && v.status !== 'match' ? `<div class="warn diff"><b>${v.status === 'differs' ? 'Text differs from' : 'Modified by design from'} ${esc(c.plays_as)}</b>
          <dt>CSV</dt><dd>${esc(v.csv)}</dd><dt>Real card (renamed)</dt><dd>${esc(v.proposed)}</dd></div>` : ''}
      ${v && v.cost ? `<div class="warn">Cost ${esc(v.cost.csv)} vs real ${esc(v.cost.real)}</div>` : ''}
      ${editing ? editForm(c) : `<dl>
        ${field('job', 'Deck job')}${field('plain', 'In plain English')}${field('art_direction', 'Art direction')}
        ${field('inspired_by', 'Inspired by')}${field('notes', 'Design notes')}${field('text_source', 'Text source')}</dl>`}
      ${protos.length ? `<dt>Prototype</dt><div class="protos">${protos.map(f => `<a href="/proto/${esc(f)}" target="_blank"><img src="/proto/${esc(f)}"></a>`).join('')}</div>` : ''}
      ${stageBlock(c)}
      ${a && a.candidates.length ? `<dt>Art candidates (click to pick)</dt><div class="cands">${a.candidates.map(f =>
          `<img src="/art/${esc(f)}" data-f="${esc(f)}" class="${f === a.selected ? 'on' : ''}" title="${esc(f)}">`).join('')}</div>` : ''}
      ${nearBlock(c)}
      <dt>Feedback</dt>${feedbackBlock(c.num)}`;
    const fin = finalOf(c);
    const big = fin && !showLive ? finalImg(fin, 380) : MCard.renderCard(c, { width: 380, art: artOf(c), frame: FRAME });
    d.querySelector('.big').appendChild(big);
    if (!fin || showLive) MCard.fitText(big);
    if (fin) {
      d.querySelector('.big').insertAdjacentHTML('beforeend', `<div class="finalbar">${showLive ? 'Live render (not the print)' : 'The polished final — this is what prints'}
        <button id="live-toggle">${showLive ? 'Show the final' : 'Compare: live render'}</button>
        <a href="/art/${esc(fin)}" target="_blank">open full size</a></div>`);
      $('live-toggle').onclick = () => { showLive = !showLive; detail(c); };
    }
    const refresh = () => detail(S.set.cards.find(x => x.num === c.num));
    $('ed-open').onclick = () => { editing = !editing; refresh(); };
    if (editing) {
      $('ed-cancel').onclick = () => { editing = false; refresh(); };
      $('ed-save').onclick = async () => {
        const fields = {};
        d.querySelectorAll('.edit [data-k]').forEach(i => { if (i.value !== (c[i.dataset.k] ?? '')) fields[i.dataset.k] = i.value; });
        if (!Object.keys(fields).length) { $('ed-ok').textContent = 'Nothing changed'; return; }
        const r = await post('/api/edit', { num: c.num, fields, reason: $('ed-why').value });
        const out = await r.json();
        if (!r.ok) { $('ed-ok').textContent = out.error; return; }
        editing = false; await load(); draw(); refresh();
      };
    }
    d.querySelectorAll('.cands img').forEach(img => img.onclick = async () => {
      await post('/api/select-art', { num: c.num, file: img.dataset.f });
      await load(); draw(); refresh();
    });
    wireFeedback(c.num, refresh);
    // Sean's two sign-offs are TOGGLES: click to approve (an optional note), click again to
    // withdraw. Both are commits in the set's own git.
    d.querySelectorAll('[data-approve]').forEach(b => b.onclick = async () => {
      const which = b.dataset.approve, on = b.dataset.on !== 'true';
      const note = d.querySelector(`#ap-${which}`);
      const r = await post('/api/approve', { num: c.num, which, on, words: note ? note.value : '' });
      const out = await r.json();
      if (!r.ok) { d.querySelector(`#ap-${which}-msg`).textContent = out.error; return; }
      await load(); draw(); refresh();
    });
  }

  let showLive = false;
  const finalOf = c => ((S.stages || {})[String(c.num)] || {}).polished || null;
  const finalApproved = c => !!(((S.stages || {})[String(c.num)] || {}).final_approved);
  function finalImg(src, w) {
    const img = document.createElement('img');
    img.src = `/art/${src}`; img.className = 'finalimg';
    img.style.width = w + 'px'; img.style.height = Math.round(w * 88 / 63) + 'px';
    return img;
  }

  // THE NINE STAGES (studio/pipeline.py): where this card stands, what is missing, and Sean's
  // two sign-offs -- the art (stage 6) and the finished card (stage 9), each in his words.
  const STAGE_LABELS = ['refs', 'base', 'prompt', 'style card', 'art', 'art OK', 'frame', 'polish', 'final OK'];
  function stageBlock(c) {
    const s = (S.stages || {})[String(c.num)];
    if (!s) return '';
    const ticks = STAGE_LABELS.map((l, i) => `<span class="stg ${s.done[i + 1] ? 'ok' : ''}${s.stage === i + 1 ? ' now' : ''}">${i + 1} ${l}</span>`).join('');
    const sign = (which, label, signed) => signed
      ? `<div class="approve on"><button class="toggle on" data-approve="${which}" data-on="true" title="click to withdraw">✓ ${label.replace('Approve', '').trim()} approved</button>
           <span class="signed">“${esc(signed.words)}” <small>${esc(String(signed.at).slice(0, 16).replace('T', ' '))}</small></span><span id="ap-${which}-msg" class="err"></span></div>`
      : `<div class="approve"><button class="toggle" data-approve="${which}" data-on="false">${label}</button><input id="ap-${which}" placeholder="optional note"><span id="ap-${which}-msg" class="err"></span></div>`;
    const finals = s.framed ? `<div class="finals">${s.framed ? `<figure><img src="/art/${esc(s.framed)}"><figcaption>framed</figcaption></figure>` : ''}${s.polished ? `<figure><img src="/art/${esc(s.polished)}"><figcaption>polished</figcaption></figure>` : ''}</div>` : '';
    return `<dt>Pipeline — ${s.stage > 9 ? 'DONE (final approved)' : 'waiting on stage ' + s.stage + ': ' + esc(s.label)}${s.spent_usd ? ' · $' + s.spent_usd.toFixed(2) : ''}</dt>
      <div class="stages">${ticks}</div>${s.missing ? `<div class="next">${esc(s.missing)}</div>` : ''}
      ${s.stage >= 6 || s.art_approved ? sign('art', 'Approve art', s.art_approved) : ''}
      ${finals}
      ${s.polished ? sign('final', 'Approve final', s.final_approved) : ''}`;
  }

  function count(list, key) {
    const m = {};
    list.forEach(c => { const k = key(c); if (k !== null && k !== undefined) m[k] = (m[k] || 0) + 1; });
    return m;
  }
  const bars = m => Object.entries(m).map(([k, n]) => `<div class="bar-row"><span>${esc(k)}</span><i style="width:${n * 6}px"></i><b>${n}</b></div>`).join('');

  function deckPane() {
    current = null; draw();
    const cards = S.set.cards;
    const nonland = cards.filter(c => c.card_type !== 'Land');
    const curve = count(nonland, c => { const v = parseInt(c.mv || '0', 10); return v >= 7 ? '7+' : String(v); });
    const sorted = Object.fromEntries(Object.entries(curve).sort());
    const pips = {};
    nonland.forEach(c => (c.symbols || []).forEach(s => { if ('WUBRG'.includes(s)) pips[s] = (pips[s] || 0) + 1; }));
    const d = $('detail');
    d.innerHTML = `
      <h2>The deck</h2>
      <div class="meta">${cards.length} cards · ${cards.filter(c => c.card_type === 'Land').length} lands ·
        ${cards.filter(c => c.supertype === 'Legendary').length} legendary · ${cards.filter(c => c.game_changer).length} Game Changers</div>
      <dt>Groups</dt>${bars(count(cards, c => c.group))}
      <dt>Card types</dt>${bars(count(cards, c => c.card_type))}
      <dt>Curve (nonland)</dt>${bars(sorted)}
      <dt>Coloured pips (nonland)</dt>${bars(pips)}
      <dt>Who's in it</dt>${bars(count(cards, c => c.tie))}
      <dt>Deck notes</dt>${feedbackBlock('deck')}
      <dt>History</dt>${S.history.map(h => `<div class="hist"><small>${esc(h.sha)} · ${esc(h.date)}</small><br>${esc(h.subject)}</div>`).join('')}`;
    wireFeedback('deck', deckPane);
  }

  // A small markdown reader for the set's own pages (headings, lists, quotes, tables, bold).
  function md(src) {
    const inline = x => esc(x).replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>').replace(/\*([^*]+)\*/g, '<i>$1</i>')
      .replace(/`([^`]+)`/g, '<code>$1</code>');
    const out = []; let list = false, table = [];
    const flushTable = () => { if (!table.length) return;
      const rows = table.filter(r => !/^\|[\s|:-]+\|$/.test(r)).map(r => r.slice(1, -1).split('|').map(c => inline(c.trim())));
      out.push('<table>' + rows.map((r, i) => '<tr>' + r.map(c => i ? `<td>${c}</td>` : `<th>${c}</th>`).join('') + '</tr>').join('') + '</table>');
      table = []; };
    src.split('\n').forEach(line => {
      if (line.startsWith('|')) { table.push(line.trim()); return; } flushTable();
      if (/^\s*[-*] /.test(line) || /^\d+\. /.test(line)) { if (!list) { out.push('<ul>'); list = true; }
        out.push('<li>' + inline(line.replace(/^\s*([-*]|\d+\.) /, '')) + '</li>'); return; }
      if (list) { out.push('</ul>'); list = false; }
      if (/^### /.test(line)) out.push('<h3>' + inline(line.slice(4)) + '</h3>');
      else if (/^## /.test(line)) out.push('<h2>' + inline(line.slice(3)) + '</h2>');
      else if (/^# /.test(line)) out.push('<h1>' + inline(line.slice(2)) + '</h1>');
      else if (/^> ?/.test(line)) out.push('<blockquote>' + inline(line.replace(/^> ?/, '')) + '</blockquote>');
      else if (/^---+$/.test(line.trim())) out.push('<hr>');
      else if (line.trim()) out.push('<p>' + inline(line) + '</p>');
    });
    flushTable(); if (list) out.push('</ul>');
    return out.join('');
  }

  function docPane(folder, which) {
    current = null; draw();
    const pages = S.docs[folder] || {};
    const names = Object.keys(pages);
    which = which || names[0];
    const d = $('detail');
    d.innerHTML = `<div class="tabs">${names.map(n => `<a href="#" data-n="${esc(n)}">${esc(n)}</a>`).join('')}</div>
      <div class="doc">${names.length ? md(pages[which]) : '<p>Nothing here yet.</p>'}</div>
      <dt>Notes on this page</dt>${feedbackBlock('deck')}`;
    d.querySelectorAll('.tabs a').forEach(a => a.onclick = e => { e.preventDefault(); docPane(folder, a.dataset.n); });
    wireFeedback('deck', () => docPane(folder, which));
    const ta = $('fb-text'); if (ta) ta.placeholder = `Notes on ${folder}/${which}…`;
    $('fb-send').onclick = async () => {
      const text = $('fb-text').value.trim(); if (!text) return;
      await post('/api/feedback', { num: null, kind: `${folder}/${which}`, text });
      await load(); docPane(folder, which);
    };
  }

  // Flavor review: every card's current line beside the proposal, editable; "Use" writes it
  // through /api/edit (one private commit each), "Keep current" just closes the row, a note
  // lands in feedback.jsonl as kind "flavor".
  let flavorMode = false;
  function flavorPane() {
    flavorMode = true;
    const grid = $('grid');
    grid.className = 'flavor';
    const P = S.flavor;
    if (!P) { grid.innerHTML = '<p>No flavour proposal yet.</p>'; return; }
    const byNum = Object.fromEntries(S.set.cards.map(c => [c.num, c]));
    const decided = r => byNum[r.num] && (byNum[r.num].flavor === r.proposed || r._kept);
    const open = P.rows.filter(r => !decided(r));
    grid.innerHTML = `<div class="fl-head"><b>${esc(P.title)}</b> · ${open.length} of ${P.rows.length} undecided ·
      written from the story bible (Story button) <button id="fl-all" class="ghost small">Use every undecided proposal</button>
      <button id="fl-back" class="ghost small">Back to cards</button></div>` +
      P.rows.map(r => { const c = byNum[r.num] || {}; const same = c.flavor === r.proposed;
        return `<div class="fl-row ${decided(r) ? 'done' : ''}" data-n="${r.num}">
          <div class="fl-name" data-open="${r.num}">#${r.num} ${esc(c.name || r.name)}<small>${esc(c.type_line || '')}</small></div>
          <div class="fl-cur ${same ? '' : 'old'}">${esc(c.flavor) || '<span style="color:#666">(none)</span>'}</div>
          <div class="fl-new"><textarea data-n="${r.num}">${esc(same ? c.flavor : r.proposed)}</textarea></div>
          <div class="fl-act"><button data-use="${r.num}">Use this</button>
            <button class="ghost" data-keep="${r.num}">Keep current</button>
            <input data-note="${r.num}" placeholder="note for Jarvis…">
            <span class="fl-state">${same ? 'on the card' : ''}</span></div></div>`; }).join('');
    $('fl-back').onclick = () => { flavorMode = false; grid.className = ''; draw(); deckPane(); };
    grid.querySelectorAll('[data-open]').forEach(el => el.onclick = () => {
      const c = byNum[+el.dataset.open]; current = c.num; detail(c); });
    grid.querySelectorAll('[data-use]').forEach(b => b.onclick = async () => {
      const n = +b.dataset.use, text = grid.querySelector(`textarea[data-n="${n}"]`).value;
      const note = grid.querySelector(`input[data-note="${n}"]`).value.trim();
      await post('/api/edit', { num: n, fields: { flavor: text }, reason: 'flavor pass' + (note ? ': ' + note : '') });
      if (note) await post('/api/feedback', { num: n, kind: 'flavor', text: note });
      await load(); flavorPane(); });
    grid.querySelectorAll('[data-keep]').forEach(b => b.onclick = async () => {
      const n = +b.dataset.keep, note = grid.querySelector(`input[data-note="${n}"]`).value.trim();
      P.rows.find(r => r.num === n)._kept = true;
      if (note) { await post('/api/feedback', { num: n, kind: 'flavor', text: note }); await load(); }
      flavorPane(); });
    $('fl-all').onclick = async () => {
      const changes = {};
      open.forEach(r => { changes[r.num] = { flavor: grid.querySelector(`textarea[data-n="${r.num}"]`).value }; });
      await post('/api/edit-many', { changes, reason: `flavor pass: ${open.length} proposals used as written` });
      await load(); flavorPane(); };
  }

  await load();
  $('flavor-btn').onclick = flavorPane;
  $('story-btn').onclick = () => { if (flavorMode) { flavorMode = false; $('grid').className = ''; } docPane('story'); };
  $('family-btn').onclick = () => docPane('characters');
  $('prop-btn').onclick = () => docPane('proposals');
  options($('f-group'), S.set.cards.map(c => c.group));
  options($('f-tie'), S.set.cards.map(c => c.tie));
  options($('f-type'), S.set.cards.map(c => c.card_type));
  ['f-group', 'f-tie', 'f-type', 'f-flag'].forEach(id => $(id).onchange = draw);
  $('f-q').oninput = draw;
  $('deck-btn').onclick = deckPane;
  await MCard.ready();
  draw();
  deckPane();
})();
