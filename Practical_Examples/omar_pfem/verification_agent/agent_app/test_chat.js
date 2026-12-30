// Chat mode of the agent app, end to end in Chromium with a stand-in for Claude that calls the two page tools.
// Serve agent_app (python3 -m http.server 8765) and run: node test_chat.js
const { chromium } = require('playwright');
(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  const errs = []; p.on('pageerror', (e) => errs.push(String(e))); p.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
  await p.addInitScript(() => {
    window.__calls = [];
    const fake = async (msgs, opts) => {
      const T = Object.fromEntries(opts.tools.map((t) => [t.name, t]));
      // a rectangle 3:1, clamped left, loaded right: two clamped-free right angles, two free-free right angles
      const c1 = await T.corner_exponent.execute({angle_deg: 90, edge_a: 'clamped', edge_b: 'free'});
      const c2 = await T.corner_exponent.execute({angle_deg: 90, edge_a: 'free', edge_b: 'free'});
      const lam = Math.min(...[c1.exponent, c2.exponent].filter((x) => x !== null), 2);
      const ns = [c1, c1, c2, c2].filter((c) => c.exponent !== null && c.exponent < 1).length;
      const r = await T.decide_level.execute({circle_holes: 1, polygon_holes: 0, outer_vertices: 4, lambda_min: lam, n_stress_singular: ns,
        aspect: 3, symmetry_bc: 0, bending: 0, qoi: 'stress_L2', target: 0.01});
      window.__calls.push({c1, c2, r, first: msgs[0].content.slice(0, 40), n: msgs.length});
      opts.onText({text: 'partial'});
      return {text: 'The agent chose ' + r.level_chosen_by_agent + '.', truncated: false};
    };
    window.claude = {use: (name) => Promise.resolve(name === 'sample' ? fake : null)};
  });
  await p.goto('http://localhost:8765/index.html');
  await p.waitForSelector('#app:not([hidden])', {timeout: 60000});
  await p.click('#m-say');
  await p.fill('#say', 'A plate three times as long as high, clamped left, pulled right, one hole; stress within 1%.');
  await p.click('#send');
  await p.waitForFunction(() => window.__calls.length === 1 && !document.getElementById('send').disabled);
  const res = await p.evaluate(() => {
    const c = window.__calls[0];
    return {c, lvl: document.getElementById('lvl').textContent, q: document.getElementById('q').value, t: document.getElementById('t').value,
            lm: document.getElementById('f-lm').value, ns: document.getElementById('f-ns').value,
            chat: [...document.querySelectorAll('#chat .msg')].map((m) => m.className + ': ' + m.textContent)};
  }).catch((e) => ({err: String(e)}));
  // the same decision directly from agent_core on the same memory
  const direct = await p.evaluate(async () => {
    const mem = await (await fetch('memory.json')).json(); const ix = AgentCore.index(mem);
    const fv = AgentCore.fvec({circle_holes: 1, polygon_holes: 0, outer_vertices: 4, lambda_min: window.__calls[0].c1.exponent, n_stress_singular: 2, aspect: 3, symmetry_bc: 0, bending: 0});
    const r = AgentCore.decide(ix, fv, 'stress_L2', 0.01, null);
    return {level: r.level, near: r.near.map((c) => c.name)};
  });
  console.log(JSON.stringify({c1: res.c?.c1, c2: res.c?.c2, level_tool: res.c?.r.level_chosen_by_agent, near_tool: res.c?.r.nearest_classes,
    direct, rare: res.c?.r.rare_features, record: res.c?.r.record_in_round_NB, page_level: res.lvl, q: res.q, t: res.t, lm: res.lm, ns: res.ns,
    first: res.c?.first, chat: res.chat, errs}, null, 1));
  // a second turn carries the history
  await p.fill('#say', 'And within 0.1%?'); await p.click('#send');
  await p.waitForFunction(() => window.__calls.length === 2 && !document.getElementById('send').disabled);
  console.log('second turn messages sent:', await p.evaluate(() => window.__calls[1].n));
  await b.close();
})();
