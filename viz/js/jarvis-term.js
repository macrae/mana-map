/* The Jarvis terminal (2026-12-10) — viz/jarvis.html, local only.
 *
 * A real terminal, not a chat box: `manamap serve` holds ONE `claude` session in a pty
 * (src/manamap/term.py) and this draws it with xterm.js. Type `/jarvis …` exactly as in
 * your own terminal; skills, memory and approvals are the session's own. Reload the page
 * and the same session is still there, its recent screen replayed.
 *
 * Nothing starts on page load: a session that exists is attached to, and a new one starts
 * only when you press the button. The page can type into the session; it cannot choose what
 * runs (the command is fixed on the server). */
(function () {
  'use strict';
  var box = document.getElementById('jbTerm');
  if (!box || !window.Terminal) return;
  var screen = document.getElementById('jbTermScreen'), say = document.getElementById('jbTermSay'),
      go = document.getElementById('jbTermGo'), fresh = document.getElementById('jbTermFresh');
  var term = null, fit = null, offset = 0, run = 0, queue = Promise.resolve(), pending = '';

  function api(name, body) {
    return fetch('/api/' + name, { method: 'POST', headers: { 'Content-Type': 'application/json' },
                                   body: JSON.stringify(body || {}) })
      .then(function (r) { return r.json(); })
      .then(function (j) { if (j.error) throw new Error(j.error); return j.result; });
  }
  function status(text, live) {
    say.textContent = text; box.dataset.state = live;
    go.hidden = live === 'live'; fresh.hidden = live !== 'live';
  }
  function bytes(b64) {
    var raw = atob(b64), out = new Uint8Array(raw.length);
    for (var i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
    return out;
  }
  function make() {
    if (term) return;
    var css = getComputedStyle(document.documentElement);
    function tok(name, fallback) { return (css.getPropertyValue(name) || '').trim() || fallback; }
    term = new window.Terminal({
      fontFamily: '"IBM Plex Mono", ui-monospace, Menlo, monospace', fontSize: 13, lineHeight: 1.25,
      cursorBlink: true, scrollback: 8000, allowProposedApi: false,
      theme: { background: '#000000', foreground: tok('--ink', '#efe6cf'), cursor: tok('--phosphor', '#e3c56b'),
               cursorAccent: '#000000', selectionBackground: 'rgba(227,197,107,.3)' } });
    fit = new window.FitAddon.FitAddon();
    term.loadAddon(fit);
    term.open(screen);
    fit.fit();
    // Keystrokes go in order: one write at a time, whatever was typed meanwhile sent together.
    term.onData(function (data) {
      pending += data;
      queue = queue.then(function () {
        if (!pending) return null;
        var send = pending; pending = '';
        return api('term/write', { data: send }).catch(function (e) { status(e.message, 'ended'); });
      });
    });
    term.onResize(function (size) { api('term/resize', { cols: size.cols, rows: size.rows }).catch(function () {}); });
    window.addEventListener('resize', function () { if (term) fit.fit(); });
  }
  function pump(mine) {
    if (mine !== run) return;
    api('term/read', { offset: offset }).then(function (r) {
      if (mine !== run) return;
      if (!r.open) { status('No session. Start one to talk to Jarvis.', 'idle'); return; }
      if (r.data) term.write(bytes(r.data));
      offset = r.offset;
      box.dataset.offset = offset;                       // for the tests: how much has been drawn
      if (!r.alive) { status('The session ended (exit ' + r.exit + ').', 'ended'); return; }
      pump(mine);
    }).catch(function () { if (mine === run) setTimeout(function () { pump(mine); }, 2000); });
  }
  function attach(state) {
    make();
    term.reset();
    offset = state.start || 0;
    run += 1;
    status('Your Claude Code session. Type /jarvis and a question.', 'live');
    term.focus();
    pump(run);
  }
  function open(isFresh) {
    status('Starting…', 'starting');          // shown first: the screen needs its height to be measured
    make();
    fit.fit();
    api('term/open', { cols: term.cols, rows: term.rows, fresh: !!isFresh }).then(attach)
      .catch(function (e) { status(e.message, 'ended'); });
  }

  go.addEventListener('click', function () { open(false); });
  fresh.addEventListener('click', function () { open(true); });
  // A session already running is attached to; otherwise wait to be asked.
  api('term/state').then(function (s) {
    box.hidden = false;
    if (s.open && s.alive) open(false);
    else status('No session. Start one to talk to Jarvis.', 'idle');
  }).catch(function () { box.hidden = true; });      // no local server: the board says so itself
})();
