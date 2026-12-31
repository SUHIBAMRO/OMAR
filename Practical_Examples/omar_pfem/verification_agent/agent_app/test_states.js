// S4: what the agent app does when something fails or is slow, and its keyboard use, end to end in Chromium.
// Serve agent_app (python3 -m http.server 8765) and run: node test_states.js   (about 30 s; URL in the environment
// variable APP_URL overrides the default, for running it against another copy of the page)
// Exits 1 with the list of failures. Claude is replaced by a stand-in (window.claude.use('sample') is stubbed).
const { chromium } = require('playwright');
const http = require('http');

const URL = process.env.APP_URL || 'http://localhost:8765/index.html';
const fails = [];
const check = (ok, what, got) => { if (!ok) fails.push(what + (got === undefined ? '' : ' -- got ' + JSON.stringify(got))); };
const SLOW = 'The connection is slow';

// every page: fonts answered locally, page errors and console errors collected
const errs = [];
async function page(b, opts = {}) {
  const p = await b.newPage(opts);
  await p.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.fulfill({status: 200, contentType: 'text/css', body: ''}));
  p.on('pageerror', (e) => errs.push(String(e)));
  p.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errs.push(m.text()); });
  return p;
}
const ready = (p) => p.waitForSelector('#app:not([hidden])', {timeout: 40000});

// a stand-in for Claude whose answers wait until the test releases them: __pending[i].opts.onText / __release(i, text)
const stub = () => {
  window.__pending = []; window.__calls = 0;
  const fake = (msgs, opts) => new Promise((res) => { window.__calls++; window.__pending.push({res, opts}); });
  window.__release = (i, text) => { const c = window.__pending[i]; c.opts.onText && c.opts.onText({text}); c.res({text}); };
  window.claude = {use: (name) => Promise.resolve(name === 'sample' ? fake : null)};
};

// the class the page should take for a typed text: exact (any case), else the shortest name starting with, else
// containing, the text; ties in code-point order (written apart from the page)
const expectClass = (names, v) => {
  const lc = v.trim().toLowerCase();
  for (const f of [(n) => n.toLowerCase() === lc, (n) => n.toLowerCase().startsWith(lc), (n) => n.toLowerCase().includes(lc)]) {
    const m = names.filter(f).sort((a, b) => a.length - b.length || (a < b ? -1 : a > b ? 1 : 0));
    if (m.length) return m[0];
  }
  return null;
};

(async () => {
  const b = await chromium.launch();

  // 1-2. at the same time: A fails with 404 (and later retries), B is slow (17 s), C, D and F get a file they cannot read,
  // E fails with 500
  {
    const A = await page(b), B = await page(b), C = await page(b), D = await page(b), E = await page(b), F = await page(b);
    let failA = true;
    await A.route(/memory\.json$/, (r) => (failA ? r.fulfill({status: 404, body: 'not found'}) : r.continue()));
    await B.route(/memory\.json$/, async (r) => { await new Promise((s) => setTimeout(s, 17000)); await r.continue(); });
    await C.route(/memory\.json$/, (r) => r.fulfill({status: 200, contentType: 'application/json', body: '{"bad": 1}'}));
    await D.route(/memory\.json$/, (r) => r.fulfill({status: 200, contentType: 'application/json', body: 'not json {'}));
    await E.route(/memory\.json$/, (r) => r.fulfill({status: 500, body: 'server error'}));
    await F.route(/memory\.json$/, (r) => r.fulfill({status: 200, contentType: 'text/html',          // e.g. a sign-in page
      body: '<!doctype html><html><head><title>Sign in</title></head><body><p>Please sign in.</p></body></html>'}));
    const t0 = Date.now();
    await Promise.all([A.goto(URL), B.goto(URL), C.goto(URL), D.goto(URL), E.goto(URL), F.goto(URL)]);
    await A.waitForSelector('#retry:not([hidden])', {timeout: 15000});
    const msg = await A.textContent('#load-msg');
    check(/could not be loaded \(the server answered 404/.test(msg) && /try again/i.test(msg), '404: message', msg);
    check(await A.evaluate(() => document.activeElement.id) === 'retry', '404: focus on Try again');
    check(await A.isHidden('#app'), '404: app stays hidden');
    const live = await A.evaluate(() => ({box: document.getElementById('loading').getAttribute('aria-live') || document.getElementById('loading').getAttribute('role'),
      bytes: document.getElementById('bytes').getAttribute('aria-hidden'), msg: document.getElementById('load-msg').getAttribute('role'),
      slow: document.getElementById('slow').getAttribute('role')}));
    check(live.box === null && live.bytes === 'true' && live.msg === 'status' && live.slow === 'status',
      'loading: only the message and the slow note are live; the byte counter is hidden from screen readers', live);
    await E.waitForFunction(() => /could not be/.test(document.getElementById('load-msg').textContent), null, {timeout: 15000});
    const m500 = await E.textContent('#load-msg');
    check(/could not be loaded \(the server answered 500/.test(m500) && /try again/i.test(m500), '500: message', m500);
    check(await E.isVisible('#retry'), '500: Try again shown');
    for (const [P, name] of [[C, 'wrong structure'], [D, 'not JSON'], [F, 'an HTML page']]) {
      await P.waitForFunction(() => /could not be/.test(document.getElementById('load-msg').textContent), null, {timeout: 15000});
      check(/arrived but could not be read .*Trying again will not help/.test(await P.textContent('#load-msg')), name + ': says trying again will not help', await P.textContent('#load-msg'));
      check(await P.isHidden('#retry'), name + ': no Try again button');
    }
    await B.waitForTimeout(Math.max(0, 1500 - (Date.now() - t0)));
    check(await B.textContent('#slow') === '', 'slow: no note in the first seconds', await B.textContent('#slow'));
    await B.waitForTimeout(Math.max(0, 15800 - (Date.now() - t0)));
    check((await B.textContent('#slow')).startsWith(SLOW), 'slow: note after 15 s', await B.textContent('#slow'));
    check(await A.textContent('#slow') === '', 'failed load: no slow note 15 s later (its timer was stopped)', await A.textContent('#slow'));
    await ready(B);
    check(await B.textContent('#slow') === '', 'slow: note cleared when loaded');
    failA = false; await A.click('#retry');
    await ready(A);
    check(await A.isHidden('#loading'), 'retry: loading box hidden after success');
    check(await A.evaluate(() => document.activeElement.id) === 'm-new', 'retry: focus on the first control, not lost');
    check(await A.evaluate(() => document.querySelectorAll('#cls-list option').length) === 5000, 'retry: 5,000 classes, listeners once');
    for (const P of [A, B, C, D, E, F]) await P.close();
  }
  {
    const p = await page(b), seen = [];
    await p.exposeFunction('__seen', (t) => seen.push(t));
    await p.addInitScript(() => {
      new MutationObserver(() => { const e = document.getElementById('bytes'); if (e && e.textContent) window.__seen(e.textContent); })
        .observe(document, {subtree: true, childList: true, characterData: true});
    });
    await p.goto(URL); await ready(p);
    check(seen.some((t) => / of \d+\.\d MB received$/.test(t)), 'progress: "x of y MB received"', seen.slice(-2));
    await p.close();
  }

  // 3-6. the chat: empty Ask, busy Ask, stale status lines, New conversation during an answer, a dropped answer
  {
    const p = await page(b, {viewport: {width: 1200, height: 900}});
    await p.addInitScript(stub);
    await p.goto(URL); await ready(p);
    await p.click('#m-say');
    const st = () => p.textContent('#say-status');
    check(await p.evaluate(() => getComputedStyle(document.getElementById('say-status')).display) !== 'none', 'status line stays in the page when empty (live region)');
    await p.click('#send');
    check(/Write the problem in the box first/.test(await st()), 'empty Ask: status');
    check(await p.evaluate(() => document.activeElement.id) === 'say', 'empty Ask: focus in the box');
    await p.type('#say', 'q');
    check(await st() === '', 'empty-box message cleared when typing', await st());
    await p.fill('#say', '');

    await p.fill('#say', 'first question'); await p.focus('#say'); await p.keyboard.press('Control+Enter');
    const sent = await p.waitForFunction(() => window.__calls === 1, null, {timeout: 3000}).then(() => true, () => false);
    check(sent, 'Ctrl+Enter sends when no answer is running');
    if (!sent) { await p.click('#send'); await p.waitForFunction(() => window.__calls === 1); }
    check(await p.isDisabled('#send'), 'busy: Ask disabled');
    await p.fill('#say', 'second question'); await p.focus('#say'); await p.keyboard.press('Control+Enter');
    check(/still being written/.test(await st()), 'busy Ctrl+Enter: status says why', await st());
    check(await p.evaluate(() => window.__calls) === 1, 'busy Ctrl+Enter: no second call');
    const kept = await p.inputValue('#say');
    check(kept === 'second question', 'busy Ctrl+Enter: the typed text stays in the box', kept);
    if (kept !== 'second question') await p.fill('#say', 'second question');
    await p.evaluate(() => window.__release(0, 'FIRST ANSWER'));
    await p.waitForFunction(() => document.getElementById('chat').textContent.includes('FIRST ANSWER'));
    check(!(await p.isDisabled('#send')), 'first answer done: Ask enabled');
    check(await st() === '', '"still being written" cleared when the answer is done', await st());

    await p.click('#send');                                         // the second question
    await p.waitForFunction(() => window.__calls === 2);
    await p.click('#clear');
    check(!(await p.isDisabled('#send')), 'New conversation during an answer: Ask enabled at once');
    check(/New conversation started/.test(await st()), 'New conversation: status');
    check(await p.evaluate(() => document.activeElement.id) === 'say', 'New conversation: focus in the box');
    check(await p.evaluate(() => document.querySelectorAll('#chat .msg').length) === 0, 'New conversation: chat empty');

    await p.fill('#say', 'third question'); await p.click('#send');
    await p.waitForFunction(() => window.__calls === 3);
    await p.evaluate(() => window.__pending[2].opts.onText({text: 'NEW '.repeat(2000)}));   // a long answer, still streaming
    const sc = await p.evaluate(() => { const c = document.getElementById('chat'); c.scrollTop = 0;   // the reader scrolls up
      window.__pending[1].opts.onText({text: 'OLD CHUNK'}); return c.scrollTop; });       // a chunk of the dropped answer
    check(sc === 0, 'a dropped answer does not scroll the new conversation', sc);
    await p.evaluate(() => window.__release(1, 'OLD ANSWER'));
    await p.waitForTimeout(200);
    check(!(await p.textContent('#chat')).includes('OLD'), 'dropped answer: not shown');
    check(await p.isDisabled('#send'), 'dropped answer: does not free Ask while the new one runs');
    await p.evaluate(() => window.__release(2, 'NEW ANSWER'));
    await p.waitForFunction(() => document.getElementById('chat').textContent.includes('NEW ANSWER'));
    check(!(await p.isDisabled('#send')), 'new answer done: Ask enabled');
    await p.fill('#say', 'line one'); await p.focus('#say'); await p.keyboard.press('Enter'); await p.keyboard.type('line two');
    await p.waitForTimeout(200);
    const enter = {value: await p.inputValue('#say'), calls: await p.evaluate(() => window.__calls)};
    check(enter.value === 'line one\nline two' && enter.calls === 3, 'plain Enter adds a new line and does not send', enter);
    await p.fill('#say', '');

    await p.focus('#say'); await p.keyboard.press('Tab');
    const t1 = await p.evaluate(() => document.activeElement.id); await p.keyboard.press('Tab');
    const t2 = await p.evaluate(() => document.activeElement.id);
    check(t1 === 'send' && t2 === 'clear', 'focus order: box, Ask, New conversation', [t1, t2]);
    await p.close();

    const q = await page(b);
    await q.route(/corner_table\.json$/, (r) => r.fulfill({status: 500, body: 'x'}));
    await q.addInitScript(stub);
    await q.goto(URL); await ready(q);
    await q.click('#m-say'); await q.fill('#say', 'a question'); await q.click('#send');
    await q.waitForSelector('#chat .msg.sys');
    const t = await q.textContent('#chat .msg.sys');
    check(/corner table did not load: the server answered 500/.test(t), 'corner table 500: message', t);
    check(!(await q.isDisabled('#send')), 'corner table 500: Ask enabled again');
    await q.close();
  }

  // 7. Enter in the class box; 8. scroll boxes: hint and tab stop exactly where a table overflows; 9. focus rings
  {
    const p = await page(b, {viewport: {width: 380, height: 800}});
    await p.goto(URL); await ready(p);
    await p.click('#m-cls');
    const names = await p.evaluate(() => [...document.querySelectorAll('#cls-list option')].map((o) => o.value));
    const inner = (() => { for (const n of names) for (let i = 2; i + 4 <= n.length; i++) { const s = n.slice(i, i + 4);
      if (!names.some((m) => m.toLowerCase().startsWith(s.toLowerCase()))) return s; } return null; })();
    const typed = ['X103', 'x103', '999', '  X1036_GENERATED  ', 'cook', inner, inner && inner.toUpperCase(), names[123].slice(0, 5).toLowerCase()];
    for (const v of typed.filter(Boolean)) {
      await p.fill('#cls', v); await p.press('#cls', 'Enter');
      const want = expectClass(names, v), got = await p.inputValue('#cls');
      check(want && got === want, 'Enter in class box: ' + JSON.stringify(v), [got, want]);
    }
    check(!/Type or pick/.test(await p.textContent('#lvl-note')), 'Enter in class box: a level is shown');
    await p.fill('#cls', ''); await p.press('#cls', 'Enter');
    check(await p.inputValue('#cls') === '', 'Enter in an empty class box: nothing chosen');
    await p.fill('#cls', 'zzzz-no-such'); await p.press('#cls', 'Enter');
    check(/No class name contains "zzzz-no-such"/.test(await p.textContent('#lvl-note')), 'Enter, no match: note');

    await p.click('#m-new');
    const boxes = async () => p.evaluate(() => ['near', 'rec'].map((k) => { const d = document.getElementById(k + '-box');
      return {k, over: d.scrollWidth > d.clientWidth + 1, tab: d.getAttribute('tabindex'), hint: !document.getElementById(k + '-hint').hidden,
              role: d.getAttribute('role'), name: d.getAttribute('aria-label')}; }));
    let anyOver = false;
    for (const w of [360, 380, 400, 621, 870, 1200]) {
      await p.setViewportSize({width: w, height: 800}); await p.waitForTimeout(150);
      const pg = await p.evaluate(() => [document.documentElement.scrollWidth, document.documentElement.clientWidth]);
      check(pg[0] <= pg[1], `${w} px: the page does not scroll sideways (scrollWidth <= clientWidth)`, pg);
      for (const x of await boxes()) {
        anyOver ||= x.over;
        check(x.hint === x.over && (x.tab === '0') === x.over, `${w} px, ${x.k} table: hint and tab stop exactly when it overflows`, x);
        check(x.role === 'region' && x.name, `${w} px, ${x.k} table: a named region`, x);
      }
    }
    check(anyOver, 'some width makes a table overflow (the case the hint is for)');
    await p.setViewportSize({width: 380, height: 800}); await p.waitForTimeout(150);
    await p.keyboard.press('Shift'); await p.evaluate(() => document.getElementById('near-box').focus());
    check(await p.evaluate(() => getComputedStyle(document.activeElement).outlineStyle) === 'solid', 'keyboard focus on a scroll box shows a ring');
    await p.evaluate(() => document.getElementById('rec-box').focus());
    const recRing = await p.evaluate(() => ({id: document.activeElement.id, o: getComputedStyle(document.activeElement).outlineStyle}));
    check(recRing.id === 'rec-box' && recRing.o === 'solid', 'keyboard focus on the record table box shows a ring', recRing);
    await p.click('#m-say');
    await p.focus('#send'); await p.keyboard.press('Shift+Tab');
    const ring = await p.evaluate(() => ({id: document.activeElement.id, o: getComputedStyle(document.activeElement).outlineStyle}));
    check(ring.id === 'say' && ring.o === 'solid', 'keyboard focus on the text area shows a ring', ring);
    check(await p.evaluate(() => getComputedStyle(document.querySelector('.scroll')).backgroundImage.includes('rgba(0, 0, 0')), 'scroll shadow, light theme');
    await p.close();
    const d = await page(b, {viewport: {width: 380, height: 800}, colorScheme: 'dark'});
    await d.goto(URL); await ready(d);
    check(await d.evaluate(() => getComputedStyle(document.querySelector('.scroll')).backgroundImage.includes('rgba(255, 255, 255')), 'scroll shadow, dark theme');
    await d.close();
  }
  // 8b. a table wider than its box has a scrollbar. Headless Chromium hides scrollbars unless it is started without
  // --hide-scrollbars, so this check has its own browser; the scrollbar's height is the box's height minus its inner height
  {
    const b2 = await chromium.launch({ignoreDefaultArgs: ['--hide-scrollbars']});
    try {
      const p = await page(b2, {viewport: {width: 360, height: 800}});
      await p.goto(URL); await ready(p);
      let over = 0;
      for (const w of [360, 380, 400]) {
        await p.setViewportSize({width: w, height: 800}); await p.waitForTimeout(150);
        const r = await p.evaluate(() => ({page: [document.documentElement.scrollWidth, document.documentElement.clientWidth],
          boxes: ['near', 'rec'].map((k) => { const e = document.getElementById(k + '-box'), cs = getComputedStyle(e);
            return {k, over: e.scrollWidth > e.clientWidth + 1, bar: e.offsetHeight - e.clientHeight - parseFloat(cs.borderTopWidth) - parseFloat(cs.borderBottomWidth)}; })}));
        check(r.page[0] <= r.page[1], `${w} px, scrollbars shown: the page does not scroll sideways`, r.page);
        for (const x of r.boxes) if (x.over) { over++; check(x.bar >= 4, `${w} px, scrollbars shown: the ${x.k} table is wider than its box and has a scrollbar`, x); }
      }
      check(over > 0, 'scrollbars shown: some table is wider than its box at 360-400 px', over);
      await p.close();
    } finally { await b2.close(); }
  }

  // 10. visible focus on the three mode buttons, judged from pixels: the group clips whatever is drawn outside a button,
  // so a computed outline proves nothing. Compared with the same button unfocused, each of its four sides must change by
  // a contrast of at least 3:1 within 6 px of the edge, pressed or not, light and dark, also on By features after Try
  // again is pressed with the keyboard (the page moves the focus there)
  const shot = (p, r) => p.screenshot({clip: r});
  const box = (p, id) => p.evaluate((id) => { const e = document.getElementById(id); e.scrollIntoView({block: 'center'});
    const q = e.getBoundingClientRect(), x = Math.ceil(q.left), y = Math.ceil(q.top);
    return {x, y, width: Math.floor(q.right) - x, height: Math.floor(q.bottom) - y}; }, id);
  const sides = (p, a, c) => p.evaluate(async ([a, c]) => {     // share of positions along each side where the ring shows
    const px = async (s) => { const m = await createImageBitmap(new Blob([Uint8Array.from(atob(s), (ch) => ch.charCodeAt(0))], {type: 'image/png'}));
      const o = new OffscreenCanvas(m.width, m.height).getContext('2d'); o.drawImage(m, 0, 0); return o.getImageData(0, 0, m.width, m.height); };
    const [u, f] = [await px(a), await px(c)], w = u.width, h = u.height;
    const lin = (v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
    const lum = (d, i) => 0.2126 * lin(d[i]) + 0.7152 * lin(d[i + 1]) + 0.0722 * lin(d[i + 2]);
    const cr = (x, y) => { const i = 4 * (y * w + x), p = lum(u.data, i), q = lum(f.data, i); return (Math.max(p, q) + 0.05) / (Math.min(p, q) + 0.05); };
    const side = (n, at) => { let ok = 0, all = 0; for (let s = 6; s < n - 6; s++, all++) { let m = 0; for (let d = 0; d < 6; d++) m = Math.max(m, at(s, d)); ok += m >= 3; } return all ? +(ok / all).toFixed(2) : 0; };
    return {top: side(w, (s, d) => cr(s, d)), bottom: side(w, (s, d) => cr(s, h - 1 - d)), left: side(h, (s, d) => cr(d, s)), right: side(h, (s, d) => cr(w - 1 - d, s))};
  }, [a.toString('base64'), c.toString('base64')]);
  const ringShows = async (p, id, what, focused = false) => {   // focused: the page has put the focus there already
    const r = await box(p, id);
    let a, c;
    if (focused) { c = await shot(p, r); await p.evaluate(() => document.activeElement.blur()); a = await shot(p, r); } else {
      await p.evaluate(() => document.activeElement && document.activeElement.blur()); a = await shot(p, r);
      await p.keyboard.press('Shift'); await p.focus('#' + id); c = await shot(p, r);
    }
    const fv = focused || await p.evaluate((id) => document.getElementById(id).matches(':focus-visible'), id);
    const s = await sides(p, a, c);
    check(fv && Object.values(s).every((v) => v >= 0.9), what + ': a focus ring shows on all four sides', {focusVisible: fv, ...s});
  };
  for (const [scheme, w] of [['light', 380], ['dark', 380], ['light', 1200], ['dark', 1200]]) {
    const p = await page(b, {viewport: {width: w, height: 800}, colorScheme: scheme});
    await p.goto(URL); await ready(p);
    for (const id of ['m-new', 'm-cls', 'm-say']) await ringShows(p, id, `${scheme} ${w} px, ${id} (${id === 'm-new' ? 'pressed' : 'not pressed'})`);
    await p.click('#m-say');
    for (const id of ['m-say', 'm-new']) await ringShows(p, id, `${scheme} ${w} px, ${id} (${id === 'm-say' ? 'pressed' : 'not pressed'})`);
    await p.close();
  }
  {
    const p = await page(b, {viewport: {width: 900, height: 800}});
    let fail = true;
    await p.route(/memory\.json$/, (r) => (fail ? r.fulfill({status: 404, body: 'not found'}) : r.continue()));
    await p.goto(URL); await p.waitForSelector('#retry:not([hidden])', {timeout: 15000});
    fail = false; await p.keyboard.press('Enter');                 // Try again has the focus: pressed from the keyboard
    await ready(p);
    const st = await p.evaluate(() => ({id: document.activeElement.id, fv: document.activeElement.matches(':focus-visible')}));
    check(st.id === 'm-new' && st.fv, 'Try again by keyboard: focus on By features, shown as keyboard focus', st);
    if (st.id === 'm-new') await ringShows(p, 'm-new', 'Try again by keyboard, m-new', true);
    await p.close();
  }

  // 11-12. claude.use('sample'): a refusal is not kept (the next Ask asks again); a use() that never settles (a consent
  // prompt left open) does not hold the next conversation, and its late success changes nothing
  const waitOk = (p, f, arg, ms) => p.waitForFunction(f, arg, {timeout: ms}).then(() => true, () => false);
  {
    const p = await page(b);
    await p.addInitScript(() => {
      window.__use = 0; window.__calls = 0;
      const fake = (msgs, opts) => { window.__calls++; return Promise.resolve({text: 'GRANTED ANSWER'}); };
      window.claude = {use: () => (++window.__use === 1 ? Promise.reject(Object.assign(new Error('refused'), {code: 'not_granted'})) : Promise.resolve(fake))};
    });
    await p.goto(URL); await ready(p);
    await p.click('#m-say'); await p.fill('#say', 'q1'); await p.click('#send');
    await p.waitForSelector('#chat .msg.sys');
    check(/Permission to ask Claude was not given/.test(await p.textContent('#chat .msg.sys')), 'refused: message');
    await p.fill('#say', 'q2'); await p.click('#send');
    const ok = await waitOk(p, () => document.getElementById('chat').textContent.includes('GRANTED ANSWER'), null, 5000);
    const s = await p.evaluate(() => ({use: window.__use, calls: window.__calls, chat: document.getElementById('chat').innerText}));
    check(ok && s.use === 2 && s.calls === 1, 'refused, then Ask again: permission is asked again and the answer comes', s);
    await p.close();
  }
  {
    const p = await page(b);
    await p.addInitScript(stub);
    await p.addInitScript(() => {                                  // the first use() waits until the test settles it
      window.__use = 0; const granted = window.claude.use;
      window.claude.use = (name) => (++window.__use === 1 ? new Promise((res) => { window.__late = () => res(granted(name)); }) : granted(name));
    });
    await p.goto(URL); await ready(p);
    await p.click('#m-say'); await p.fill('#say', 'question one'); await p.click('#send');
    await p.waitForFunction(() => window.__use === 1);
    await p.click('#clear');
    await p.fill('#say', 'question two'); await p.click('#send');
    const ok = await waitOk(p, () => window.__use === 2 && window.__calls === 1, null, 5000);
    const s = await p.evaluate(() => ({use: window.__use, calls: window.__calls, chat: document.getElementById('chat').innerText}));
    check(ok, 'use() never settles, New conversation, Ask: permission is asked again and the question is sent', s);
    if (ok) {
      check(await p.evaluate(() => window.__pending[0].opts && window.__pending.length === 1), 'hung use(): one call');
      await p.evaluate(() => window.__late());                     // the old use() succeeds late
      await p.waitForTimeout(300);
      const t = await p.evaluate(() => ({calls: window.__calls, chat: document.getElementById('chat').innerText, busy: document.getElementById('send').disabled}));
      check(t.calls === 1 && t.busy && !t.chat.includes('question one') && t.chat.includes('question two'), 'late success of the old use(): nothing sent, nothing shown, Ask still busy', t);
      await p.evaluate(() => window.__release(0, 'ANSWER TWO'));
      await p.waitForFunction(() => document.getElementById('chat').textContent.includes('ANSWER TWO'));
      check(!(await p.isDisabled('#send')), 'hung use(): the new answer frees Ask');
      await p.fill('#say', 'question three'); await p.click('#send');
      await p.waitForFunction(() => window.__calls === 2);
      await p.evaluate(() => window.__release(1, 'ANSWER THREE'));
      await p.waitForFunction(() => document.getElementById('chat').textContent.includes('ANSWER THREE'));
      const e = await p.evaluate(() => ({use: window.__use, sys: document.querySelectorAll('#chat .msg.sys').length}));
      check(e.use === 2 && e.sys === 0, 'hung use(): the next turn keeps the granted permission, no error shown', e);
    }
    await p.close();
  }

  // 13. memory.json with no answer at all: after 60 s the page says so and offers Try again; a download whose bytes keep
  // arriving is never cut off, however long it takes (the page's clock is faked; the bytes are real)
  {
    const T0 = new Date('2026-01-01T00:00:00Z').getTime();
    const p = await page(b);
    let hang = true;
    await p.route(/memory\.json$/, (r) => (hang ? undefined : r.continue()));   // never answered while hang
    await p.clock.install({time: T0}); await p.goto(URL); await p.clock.pauseAt(T0 + 2000);
    await p.clock.runFor(16000);
    check((await p.textContent('#slow')).startsWith(SLOW) && await p.isHidden('#retry'), 'no answer: slow note at 15 s, no Try again yet');
    await p.clock.runFor(45000);                                   // 63 s in all
    const ok = await waitOk(p, () => !document.getElementById('retry').hidden, null, 3000);
    const m = await p.textContent('#load-msg');
    check(ok && /could not be loaded \(nothing arrived from the server for 60 s\)\. Check the connection and try again/.test(m), 'no answer for 60 s: "could not be loaded" and Try again', m);
    check(await p.textContent('#slow') === '', 'no answer for 60 s: slow note cleared');
    if (ok) {
      hang = false; await p.click('#retry'); await ready(p);
      check(await p.isHidden('#loading'), 'no answer, then Try again: the memory loads');
    }
    await p.close();

    const mem = Buffer.from(await (await fetch(new globalThis.URL('memory.json', URL))).arrayBuffer());
    let out = null;
    const srv = http.createServer((req, res) => {                  // memory.json in three pieces, sent when the test says
      res.writeHead(200, {'Content-Type': 'application/json', 'Content-Length': mem.length, 'Cache-Control': 'no-store'});
      res.write(mem.subarray(0, 1000000)); out = res;
    });
    await new Promise((r) => srv.listen(0, '127.0.0.1', r));
    try {
      const g = await page(b);
      await g.route(/memory\.json$/, (r) => r.continue({url: `http://127.0.0.1:${srv.address().port}/memory.json`}));
      await g.clock.install({time: T0}); await g.goto(URL); await g.clock.pauseAt(T0 + 2000);
      await g.waitForFunction(() => /^1\.0 of /.test(document.getElementById('bytes').textContent));
      await g.clock.runFor(50000);
      out.write(mem.subarray(1000000, 2000000));
      await g.waitForFunction(() => /^2\.0 of /.test(document.getElementById('bytes').textContent));
      await g.clock.runFor(50000);                                 // 100 s in all, never 60 s without new bytes
      const st = {msg: await g.textContent('#load-msg'), retry: await g.isVisible('#retry')};
      const going = /^Loading/.test(st.msg) && !st.retry;
      check(going, 'slow download, bytes still arriving after 100 s: not cut off', st);
      if (going) {
        out.end(mem.subarray(2000000));
        await ready(g);
        check(await g.textContent('#slow') === '', 'slow download: loads, slow note cleared');
      }
      await g.close();
    } finally { srv.closeAllConnections(); srv.close(); }

    // a download cut off in the middle (the connection drops after 1 MB of the 3 MB): a message and Try again
    const cut = http.createServer((req, res) => {
      res.writeHead(200, {'Content-Type': 'application/json', 'Content-Length': mem.length, 'Cache-Control': 'no-store'});
      res.write(mem.subarray(0, 1000000), () => setTimeout(() => res.destroy(), 300));
    });
    await new Promise((r) => cut.listen(0, '127.0.0.1', r));
    try {
      const g = await page(b);
      await g.route(/memory\.json$/, (r) => r.continue({url: `http://127.0.0.1:${cut.address().port}/memory.json`}));
      await g.goto(URL);
      const ok = await waitOk(g, () => /could not be/.test(document.getElementById('load-msg').textContent), null, 20000);
      const st = {msg: await g.textContent('#load-msg'), retry: await g.isVisible('#retry')};
      check(ok && /could not be loaded \(.+\)\. Check the connection and try again/.test(st.msg) && st.retry,
        'download cut off after 1 MB: "could not be loaded" and Try again', st);
      await g.close();
    } finally { cut.closeAllConnections(); cut.close(); }
  }

  await b.close();
  check(errs.length === 0, 'no page or console errors on any page', errs);
  if (fails.length) { console.log('FAIL:\n  ' + fails.join('\n  ')); process.exit(1); }
  console.log('PASS: all state and keyboard checks');
})().catch((e) => { console.log('FAIL: ' + (e && e.stack || e)); process.exit(1); });
