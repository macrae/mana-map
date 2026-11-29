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
    B: '<path d="M15.5 3.8a8.6 8.6 0 1 0 4.7 13.4A7 7 0 1 1 15.5 3.8Z"/>',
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

  function renderCard(card, opts = {}) {
    const w = opts.width || 252;
    const el = document.createElement('div');
    el.className = 'mcard';
    el.style.setProperty('--w', w + 'px');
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
    return Promise.all(['700 12px Cinzel', '12px "EB Garamond"', 'italic 12px "EB Garamond"']
      .map(f => document.fonts.load(f))).then(() => document.fonts.ready);
  }

  window.MCard = { renderCard, fitText, symbol, rules, ready };
})();
