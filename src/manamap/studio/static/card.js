// THE card template (with card.css). renderCard(card, {width, art, bleed}) -> element.
// The viewer and the print render (print.html via Playwright) both call this, so what
// Sean proofs in the grid is what goes to the printer.
(function () {
  const ICON = {
    W: '<circle cx="12" cy="12" r="4.2"/><g stroke="currentColor" stroke-width="2" stroke-linecap="round">' +
       [0, 45, 90, 135, 180, 225, 270, 315].map(a => {
         const r = Math.PI * a / 180, c = Math.cos(r), s = Math.sin(r);
         return `<line x1="${12 + 6.3 * c}" y1="${12 + 6.3 * s}" x2="${12 + 8.6 * c}" y2="${12 + 8.6 * s}"/>`;
       }).join('') + '</g>',
    U: '<path d="M12 3.2C12 3.2 6.2 10.6 6.2 14.6a5.8 5.8 0 0 0 11.6 0C17.8 10.6 12 3.2 12 3.2Z"/>',
    B: '<path fill-rule="evenodd" d="M12 3.2c-4.4 0-7.6 3-7.6 7.2 0 2.5 1.2 4.4 3 5.5v2.6c0 .9.7 1.6 1.6 1.6h6c.9 0 1.6-.7 1.6-1.6v-2.6c1.8-1.1 3-3 3-5.5 0-4.2-3.2-7.2-7.6-7.2ZM9.2 9.6a1.9 1.9 0 1 1 0 3.8 1.9 1.9 0 0 1 0-3.8Zm5.6 0a1.9 1.9 0 1 1 0 3.8 1.9 1.9 0 0 1 0-3.8ZM12 13.6l1.2 2.2h-2.4Z"/>',
    R: '<path d="M12.6 2.8c.6 3.2 4.9 5.2 4.9 10.2a5.5 5.5 0 0 1-11 0c0-2.6 1.4-4.2 2.6-5.3.1 1.8.9 3 2.1 3.4-.6-3 .1-6 1.4-8.3Z"/>',
    G: '<circle cx="12" cy="9.3" r="6"/><rect x="10.6" y="13" width="2.8" height="7.6" rx="0.6"/>',
    T: '<path d="M7 16.5V9.2a3.6 3.6 0 0 1 3.6-3.6H17" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/><path d="M15 2.8 18.6 5.6 15 8.4Z"/>',
  };
  const HUE = { W: '#f8f3d6', U: '#a9d4f0', B: '#b9aeab', R: '#f0a17f', G: '#9ccc9c', C: '#d4cec8' };

  function symbol(s) {
    if (ICON[s]) return `<span class="ms ${s}"><svg viewBox="0 0 24 24" width="0.78em" height="0.78em" fill="currentColor">${ICON[s]}</svg></span>`;
    if (/^[WUBRG]\/[WUBRGP]$/.test(s)) {
      const [a, b] = s.split('/');
      return `<span class="ms H" style="--h1:${HUE[a]};--h2:${HUE[b] || '#d4cec8'}">${a}${b}</span>`;
    }
    return `<span class="ms N">${s}</span>`;
  }

  function esc(t) {
    return String(t).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  // Rules text: braces -> symbols, parentheses -> italic reminder, one <p> per line.
  function rules(text) {
    return String(text || '').split(/\n+/).filter(l => l.trim()).map(line => {
      let h = esc(line).replace(/\(([^)]*)\)/g, '<span class="reminder">($1)</span>');
      h = h.replace(/\{([^}]+)\}/g, (_, s) => symbol(s));
      h = h.replace(/^([A-Z][a-z]+(?: [a-z]+)*) — /, '<i>$1</i> — ');   // ability word
      return `<p>${h}</p>`;
    }).join('');
  }

  // Basic lands carry no oracle in the CSV; print the mana ability the rules give them.
  const BASIC = { Plains: 'W', Island: 'U', Swamp: 'B', Mountain: 'R', Forest: 'G' };

  function palette(card) {
    const raw = (card.colors || '').toUpperCase();
    const c = /^[WUBRG]+$/.test(raw) ? raw : '';            // 'Colorless' is not C-O-L-O-R…
    if (card.group === 'Commander') return ['rainbow'];
    if (card.card_type === 'Land') return ['#a8916a', '#5e4b2e'];
    const F = { W: ['#f4f1e6', '#bdb6a0'], U: ['#5d9bd4', '#1e4f86'], B: ['#6b6070', '#262029'],
                R: ['#e0704c', '#8d2b17'], G: ['#5aa36a', '#1f5a2e'] };
    const cols = c.split('').filter(x => F[x]);
    if (cols.length === 1) return F[cols[0]];
    if (cols.length > 1) return ['#ecd27a', '#9b7418'];     // gold
    return ['#c3c7cc', '#6c7279'];                          // colourless: silver
  }

  // ── THE FRAMES (2026-11-29): three treatments of one layout, Magic's reading order, every
  // graphic our own (no Wizards frame files, symbols or fonts). frames.css draws them.
  const RARITY_LETTER = { common: 'C', uncommon: 'U', rare: 'R', mythic: 'M' };
  // The set symbol: 41 Muth Drive -- a house with the porch light on.
  const SETSYM = '<svg viewBox="0 0 32 28" class="sym"><path class="ink" d="M16 1.5 1.5 13.2h4.2V26.5h20.6V13.2h4.2Z"/>' +
    '<path class="fill" d="M16 4.6 5.2 13.4h2.6v11h16.4v-11h2.6Z"/>' +
    '<rect class="ink" x="12.6" y="16" width="6.8" height="8.4" rx="0.6"/>' +
    '<circle class="light" cx="22" cy="17.2" r="1.9"/></svg>';
  // The legendary crown: a filigree arch of our own over the name plate.
  const CROWN = '<svg class="crown" viewBox="0 0 400 46" preserveAspectRatio="none"><path d="M6 44C40 44 60 30 92 30c22 0 30-14 52-14 18 0 26-12 56-14 30 2 38 14 56 14 22 0 30 14 52 14 32 0 52 14 86 14" fill="none"/>' +
    '<path class="inner" d="M6 44C40 44 60 30 92 30c22 0 30-14 52-14 18 0 26-12 56-14 30 2 38 14 56 14 22 0 30 14 52 14 32 0 52 14 86 14"/>' +
    '<path d="M200 2c-8 8-8 16 0 24 8-8 8-16 0-24Z"/><circle cx="144" cy="16" r="3.2"/><circle cx="256" cy="16" r="3.2"/>' +
    '<circle cx="92" cy="30" r="2.6"/><circle cx="308" cy="30" r="2.6"/></svg>';
  const BRUSH = '<svg viewBox="0 0 16 16" class="brush"><path d="M14.5 1.5c-2 1-6.4 5-8.2 7.6l1.6 1.6c2.6-1.8 6.6-6.2 7.6-8.2Z"/><path d="M5.6 9.8c-1.6.2-2.6 1.4-2.8 2.8-.2 1-.8 1.6-1.8 1.9 2.8.9 6 .2 6.4-2.9Z"/></svg>';

  function framedCard(card, opts, el) {
    const t = opts.frame;
    const rarity = (card.rarity || 'common').toLowerCase();
    const raw = (card.colors || '').toUpperCase();
    const cols = (/^[WUBRG]+$/.test(raw) ? raw : '').split('');
    // THE FRAME FAMILY, as real Magic assigns it: a colour frame for one colour, gold for two
    // or more (two get a split pinline), silver for a colourless artifact, a land frame for a
    // land -- tinted by the one colour it makes, split for a dual, plain otherwise -- and the
    // commander's five. A land's colours are its identity (what it makes), never its cost.
    const isLand = /Land/.test(card.card_type || '');
    const lcols = isLand ? (String(card.identity || '').toUpperCase().match(/[WUBRG]/g) || []) : [];
    const tone = card.group === 'Commander' ? 'rainbow' : isLand ? 'land'
      : cols.length === 1 ? cols[0] : cols.length > 1 ? 'gold' : 'artifact';
    const pair = isLand ? lcols : cols;
    const legendary = /Legendary/.test(card.supertype || card.type_line || '');
    const basic = card.supertype === 'Basic';
    el.className = `mcard fx f-${t} tone-${tone} rar-${rarity}` + (legendary ? ' legendary' : '') +
      (card.pt ? ' has-pt' : '') + (basic ? ' basic' : '') +
      (isLand && lcols.length === 1 ? ' land-1' : '') + (isLand && lcols.length === 2 ? ' land-2' : '') +
      (!isLand && cols.length === 2 ? ' duo' : '');
    if (pair.length >= 1) el.style.setProperty('--c1', `var(--${pair[0]})`);
    if (pair.length >= 2) el.style.setProperty('--c2', `var(--${pair[1]})`);
    let oracle = card.oracle;
    const basicSym = basic ? ((card.subtype || '').split(' ').map(x => BASIC[x]).find(Boolean)) : null;
    if (!oracle && basic && basicSym) oracle = `{T}: Add {${basicSym}}.`;
    const cost = (card.symbols || []).map(symbol).join('');
    const art = opts.art ? `<img src="${esc(opts.art)}" alt="">`
      : `<div class="placeholder">${esc(card.art_direction || 'Art to come')}</div>`;
    const flavor = card.flavor ? `<p class="flavor">${esc(card.flavor)}</p>` : '';
    const num = String(card.num).padStart(3, '0');
    const stamp = (rarity === 'rare' || rarity === 'mythic')
      ? `<div class="holo${opts.stickerGuide ? ' guide' : ''}"></div>` : '';
    el.innerHTML = `
      <div class="frame">
        ${legendary ? CROWN : ''}
        <div class="bar namebar"><span class="name">${esc(card.name)}</span><span class="cost">${cost}</span></div>
        <div class="art">${art}</div>
        <div class="bar typebar"><span class="type">${esc(card.type_line)}</span><span class="setsym ${rarity}">${SETSYM}</span></div>
        <div class="textbox">${basicSym ? `<div class="bigpip">${symbol(basicSym)}</div>` : `<div class="rules">${rules(oracle)}${flavor}</div>`}</div>
        ${card.pt ? `<div class="pt"><span>${esc(card.pt)}</span></div>` : ''}
      </div>
      <div class="info">
        <div class="l"><span>${num}/100 ${RARITY_LETTER[rarity] || 'C'}</span><span>${esc(opts.setCode || 'FAM')} • EN ${BRUSH} ${esc(opts.artist || 'OpenAI')}</span></div>
        <div class="r">™ &amp; © 2026 MacRae Household</div>
      </div>
      ${stamp}`;
    return el;
  }

  function renderCard(card, opts = {}) {
    const w = opts.width || 252;
    const el = document.createElement('div');
    el.className = 'mcard';
    el.style.setProperty('--w', w + 'px');
    if (opts.frame) {
      framedCard(card, opts, el);
      if (opts.bleed) el.classList.add('bleed');
      return el;
    }
    if (opts.bleed) el.classList.add('bleed');
    const pal = palette(card);
    if (pal[0] === 'rainbow') el.classList.add('rainbow');
    else { el.style.setProperty('--frame', pal[0]); el.style.setProperty('--frame2', pal[1]); }
    if (card.pt) el.classList.add('has-pt');

    let oracle = card.oracle;
    if (!oracle && card.supertype === 'Basic') {
      const t = (card.subtype || '').split(' ').find(x => BASIC[x]);
      if (t) oracle = `{T}: Add {${BASIC[t]}}.`;
    }
    const cost = (card.symbols || []).map(symbol).join('');
    const rarity = (card.rarity || 'common').toLowerCase();
    const art = opts.art
      ? `<img src="${esc(opts.art)}" alt="">`
      : `<div class="placeholder">${esc(card.art_direction || 'Art to come')}</div>`;
    const flavor = card.flavor ? `<p class="flavor">${esc(card.flavor)}</p>` : '';
    const num = String(card.num).padStart(3, '0');
    el.innerHTML = `
      <div class="bar"><span class="name">${esc(card.name)}</span><span class="cost">${cost}</span></div>
      <div class="art">${art}</div>
      <div class="bar"><span class="type">${esc(card.type_line)}</span><span class="setsym ${rarity}">♥</span></div>
      <div class="textbox"><div class="rules">${rules(oracle)}${flavor}</div></div>
      ${card.pt ? `<div class="pt">${esc(card.pt)}</div>` : ''}
      <div class="footer"><span>${esc(opts.setLine || 'MACRAE HOUSEHOLD')} · ${num}/100 · ${esc(card.rarity || '')}</span><span>${esc(opts.artist || 'Illus. Dad')}</span></div>`;
    return el;
  }

  // Shrink the rules text until it fits its box (call once the card is in the DOM
  // and fonts are loaded). Returns the font-size used, in em.
  function fitText(el) {
    const box = el.querySelector('.textbox'), r = el.querySelector('.rules');
    if (!box || !r) return null;
    el.querySelectorAll('.cost').forEach(c => c.closest('.bar') && c.closest('.bar').style.setProperty('--costw', c.offsetWidth + 'px'));
    const cs = getComputedStyle(box);
    const room = () => box.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
    let fs = 0.9;
    r.style.setProperty('--fs', fs + 'em');
    while (fs > 0.5 && r.offsetHeight > room()) {
      fs -= 0.02;
      r.style.setProperty('--fs', fs.toFixed(2) + 'em');
    }
    el.dataset.fs = fs.toFixed(2);
    // The name and type line shrink to their bar rather than clip.
    el.querySelectorAll('.name, .type').forEach(n => {
      let f = parseFloat(getComputedStyle(n).fontSize);
      while (f > 6 && n.scrollWidth > n.clientWidth) { f -= 0.5; n.style.fontSize = f + 'px'; }
    });
    return fs;
  }

  // Load the card fonts BEFORE measuring anything: document.fonts.ready resolves at once
  // when no text has asked for a face yet, and a card fitted in the fallback font clips.
  function ready() {
    return Promise.all(['700 12px Cinzel', '12px "EB Garamond"', 'italic 12px "EB Garamond"',
      '800 12px "Alegreya SC"', '12px "Crimson Pro"', 'italic 12px "Crimson Pro"',
      '12px "Goudy Bookletter 1911"', '700 12px "Cinzel Decorative"']
      .map(f => document.fonts.load(f))).then(() => document.fonts.ready);
  }

  window.MCard = { renderCard, fitText, symbol, rules, ready };
})();
