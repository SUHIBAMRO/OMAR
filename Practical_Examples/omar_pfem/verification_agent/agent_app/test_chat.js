// Chat mode of the agent app, end to end in Chromium with a stand-in for Claude (window.claude.use('sample') is stubbed)
// that calls the two page tools. Exits 1 with the list of failures on any mismatch, thrown check or page error.
// Serve agent_app (python3 -m http.server 8765) and run: node test_chat.js
const { chromium } = require('playwright');

const fails = [];
const check = (ok, what, got) => { if (!ok) fails.push(what + (got === undefined ? '' : ' -- got ' + JSON.stringify(got))); };

(async () => {
  const b = await chromium.launch(); const p = await b.newPage();
  const errs = []; p.on('pageerror', (e) => errs.push(String(e))); p.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
  // the web fonts are not under test: answer them locally so that the test does not depend on the network
  await p.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.fulfill({status: 200, contentType: 'text/css', body: ''}));
  await p.addInitScript(() => {
    window.__calls = [];
    let ix = null;
    const core = async () => (ix ||= AgentCore.index(await (await fetch('memory.json')).json()));
    const $ = (id) => document.getElementById(id);
    const form = () => ({ch: $('f-ch').value, ph: $('f-ph').value, ov: $('f-ov').value, ns: $('f-ns').value, lm: $('f-lm').value,
                          as: $('f-as').value, sy: $('f-sy').value, be: $('f-be').value, q: $('q').value, t: $('t').value, lvl: $('lvl').textContent});
    // a decide_level call, the form right after it and the decision of agent_core on the same features (`used`: the
    // values the page must decide with when it clamps an input)
    const decide = async (T, inp, used = {}) => {
      const r = T.decide_level.execute(inp), f = form(), u = {...inp, ...used};
      const fv = AgentCore.fvec({circle_holes: +u.circle_holes, polygon_holes: +u.polygon_holes, outer_vertices: +u.outer_vertices,
        lambda_min: +u.lambda_min, n_stress_singular: +u.n_stress_singular, aspect: +u.aspect, symmetry_bc: +u.symmetry_bc, bending: +u.bending});
      const d = AgentCore.decide(await core(), fv, inp.qoi, inp.target, null);
      return {inp, r, form: f, direct: {level: d.level, near: d.near.map((c) => c.name)}};
    };
    const attempt = (fn) => { try { return {threw: false, value: fn()}; } catch (e) { return {threw: true, msg: String(e && e.message)}; } };
    // a rectangle 3:1 clamped on the left and loaded on the right, one circular hole: two clamped-free right angles and
    // two free-free right angles; tension (bending 0) or an end load across it (bending 1)
    // S10, read during the turn: right after its first card, how far the chat is scrolled and whether the bottom of the
    // answer bubble ("Thinking…") is inside the chat's visible box; after its decision, which card buttons are disabled
    const plate = async (T, bending) => {
      const c1 = T.corner_exponent.execute({angle_deg: 90, edge_a: 'clamped', edge_b: 'free'});
      const ch = $('chat'), m = [...ch.querySelectorAll('.msg')].pop(), cr = ch.getBoundingClientRect(), mr = m.getBoundingClientRect();
      const view = {top: ch.scrollTop, text: m.textContent, bottomIn: mr.bottom >= cr.top && mr.bottom <= cr.bottom + 1};
      const c2 = T.corner_exponent.execute({angle_deg: 90, edge_a: 'free', edge_b: 'free'});
      const ex = [c1, c1, c2, c2].map((c) => c.exponent).filter((x) => x !== null);
      return {c1, c2, view, d: await decide(T, {circle_holes: 1, polygon_holes: 0, outer_vertices: 4, lambda_min: Math.min(...ex, 2),
        n_stress_singular: ex.filter((x) => x < 1).length, aspect: 3, symmetry_bc: 0, bending, qoi: 'rel_L2', target: 0.003}),
        btnOff: [...document.querySelectorAll('#chat .tool button')].map((x) => x.disabled)};
    };
    const V = {circle_holes: 1, polygon_holes: 0, outer_vertices: 4, lambda_min: 0.7112, n_stress_singular: 2, aspect: 3, symmetry_bc: 0,
               bending: 0, qoi: 'rel_L2', target: 0.01};
    const fake = async (msgs, opts) => {
      const T = Object.fromEntries(opts.tools.map((t) => [t.name, t]));
      const R0 = msgs[0].content, q = msgs[msgs.length - 1].content, rec = {n: msgs.length, first: R0.slice(0, 40), q,
        lang: R0.includes('Answer in the language the engineer writes in'),
        latest: R0.includes("The answer's language is the language of the engineer's latest message, judged by its sentences, not by its technical terms;"),
        nums: R0.includes("Copy every number from the tool results or from the engineer's message with the digits 0-9 and a decimal point, also when the engineer used other digits or a decimal comma (such as ٠٫٣ or 0,3, written 0.3); do not round it or change its value."),
        any: R0.includes('1. The engineer may write in any language'),
        fallback: R0.includes("if that message has no full sentence, use the language of its other words (not technical terms, names or numbers); if it has none, use the language of their latest earlier message that has such words, or English if there is none."),
        askLang: R0.includes('Ask any question of your own in the same language.'),
        percent: R0.indexOf("Give targets and errors in percent, as the tool results do (target_percent, the corrected errors in percent), not as fractions; an engineer's target given as a fraction is converted (0.005 is 0.5%).") > R0.indexOf('5. Answer'),
        stricter: R0.includes('else the nearest stricter one (0.001 if theirs is stricter than all three), and say so.'),
        again: R0.includes('3. Call decide_level once you have everything. Call it again in the same answer only for another quantity or target the engineer asked about, or to correct a call; the page then shows the latest decision, and its result lists the earlier ones (earlier_decisions_in_this_answer). Give each level with its own quantity and target. For a corrected call give only the corrected result, its level and its notes in place of the earlier ones; if the correction changes the features, call again for every quantity and target already decided with the old ones. The inputs of decide_level must be:'),
        // the decide_level tool description says the same as rule 3
        desc: (opts.tools.find((t) => t.name === 'decide_level') || {description: ''}).description.endsWith("From the second accepted call of an answer on, the result also lists that answer's earlier decisions (earlier_decisions_in_this_answer)."),
        // the length rule exactly as written, with all six items, and no other sentence limit anywhere in the rules: the rules
        // (without the engineer's words) contain the word "sentence" exactly 5 times (latest message judged by its sentences;
        // no full sentence; at most six short sentences; warnings in one sentence; at most two short sentences for each
        // further decision)
        six: R0.includes("Answer in plain text, no markdown, in at most six short sentences: the level the agent chose; why (the nearest classes and the corrected errors against the target, from the tool result); the target you used, if it differs from the engineer's; any assumption you made; all warnings and notes in the results in one sentence (rare features, unreliable neighbours, a clamped value, a Poisson's ratio far from the table's); and the agent's record for this quantity and target, from the result.") &&
          (R0.split('\n\nThe engineer says:\n')[0].match(/sentence/gi) || []).length === 5,
        // S3: each further decision of the same answer may add two short sentences, right after the six items
        further: R0.includes("and the agent's record for this quantity and target, from the result. For each further decision in the same answer (rule 3), add at most two short sentences: its level with its quantity and target, its reasons and its record."),
        level: R0.includes('Give the level as the tool returned it, translating only the words (level, finer than) and never the number.'),
        other: R0.includes('Quote no other number; counts (two corners, three nearest classes) may be written as words.'),
        // the rules must not contradict themselves: no older wording that allows only tool numbers or a word-count majority
        conflict: R0.includes('Quote only numbers that the tools returned') || R0.includes('most of the words')};
      window.__calls.push(rec);
      // the answer bubble as it is right after a streamed piece of text (the page's onText runs synchronously)
      const last = () => { const m = [...document.querySelectorAll('#chat .msg')].pop(); return {dir: m.dir, lang: m.getAttribute('lang'), text: m.textContent}; };
      const stream = (text) => { opts.onText({text}); return last(); };
      if (q.includes('TURN1')) Object.assign(rec, await plate(T, 0));
      else if (q.includes('TURN2')) {
        Object.assign(rec, await plate(T, 1));
        // then one decision that differs from turn 1 in all ten form fields (aspect and lambda_min are clamped)
        rec.odd = await decide(T, {circle_holes: 3, polygon_holes: 1, outer_vertices: 5, lambda_min: 0.01, n_stress_singular: 5, aspect: 25,
          symmetry_bc: 1, bending: 1, qoi: 'energy', target: 0.001}, {aspect: Math.exp(2.3), lambda_min: 0.02});
      }
      else if (q.includes('ERRORS')) {
        const C = (inp) => attempt(() => T.corner_exponent.execute(inp));
        rec.corner = {
          a0: C({angle_deg: 0, edge_a: 'free', edge_b: 'free'}), a365: C({angle_deg: 365, edge_a: 'free', edge_b: 'free'}),
          aNaN: C({angle_deg: NaN, edge_a: 'free', edge_b: 'free'}), aInf: C({angle_deg: Infinity, edge_a: 'free', edge_b: 'free'}),
          aWord: C({angle_deg: 'ninety', edge_a: 'free', edge_b: 'free'}), roller: C({angle_deg: 90, edge_a: 'roller', edge_b: 'free'}),
          nu05: C({angle_deg: 90, edge_a: 'free', edge_b: 'free', nu: 0.5}), nuNeg: C({angle_deg: 90, edge_a: 'free', edge_b: 'free', nu: -0.1}),
          nuBool: C({angle_deg: 90, edge_a: 'free', edge_b: 'free', nu: true}),
          three: C({angle_deg: -1, edge_a: 'x', edge_b: 'free', nu: 0.7}),
          snap92: C({angle_deg: 92, edge_a: 'clamped', edge_b: 'free'}), str270: C({angle_deg: '270', edge_a: 'free', edge_b: 'free'}),
          same180: C({angle_deg: 180, edge_a: 'free', edge_b: 'free'}), same178: C({angle_deg: 178, edge_a: 'clamped', edge_b: 'clamped'}),
          diff180: C({angle_deg: 180, edge_a: 'clamped', edge_b: 'free'}), cc360: C({angle_deg: 360, edge_a: 'clamped', edge_b: 'clamped'}),
          ss270: C({angle_deg: 270, edge_a: 'symmetry', edge_b: 'symmetry'}), ss360: C({angle_deg: 360, edge_a: 'symmetry', edge_b: 'symmetry'}),
          nu032: C({angle_deg: 90, edge_a: 'free', edge_b: 'clamped', nu: 0.32}), nu02: C({angle_deg: 90, edge_a: 'free', edge_b: 'clamped', nu: 0.2}),
          nu0495: C({angle_deg: 90, edge_a: 'free', edge_b: 'clamped', nu: 0.495}), nu049: C({angle_deg: 90, edge_a: 'free', edge_b: 'clamped', nu: 0.49}),
          hex: C({angle_deg: '0x5A', edge_a: 'free', edge_b: 'clamped'}), deg4: C({angle_deg: 4, edge_a: 'free', edge_b: 'free'}), nuStr: C({angle_deg: 90, edge_a: 'free', edge_b: 'clamped', nu: '0.45'}),
          a1: C({angle_deg: 1, edge_a: 'free', edge_b: 'clamped'})};
        // an invalid decide_level call must throw and leave the page as it was
        const D = (inp) => { const before = form(); const x = attempt(() => T.decide_level.execute(inp)); x.unchanged = JSON.stringify(form()) === JSON.stringify(before); return x; };
        rec.decide = {
          frac: D({...V, circle_holes: 1.5}), neg: D({...V, polygon_holes: -1}), ov2: D({...V, outer_vertices: 2}),
          lm0: D({...V, lambda_min: 0}), lm25: D({...V, lambda_min: 2.5}), as05: D({...V, aspect: 0.5}), asMissing: D({...V, aspect: undefined}),
          beTrue: D({...V, bending: true}), sy2: D({...V, symmetry_bc: 2}), beWord: D({...V, bending: 'yes'}), qoi: D({...V, qoi: 'stress'}),
          t002: D({...V, target: 0.02}), nsNoLm: D({...V, n_stress_singular: 1, lambda_min: 2}), lmNoNs: D({...V, n_stress_singular: 0}),
          three: D({...V, outer_vertices: 2, bending: true, target: 0.5})};
        rec.strings = await decide(T, {...V, circle_holes: '1', symmetry_bc: '0', bending: '1', target: '0.01'});
        rec.wide = await decide(T, {...V, aspect: 25}, {aspect: Math.exp(2.3)});
        rec.sharp = await decide(T, {...V, lambda_min: 0.01, n_stress_singular: 1}, {lambda_min: 0.02});
      } else if (q.includes('ARABIC')) {
        // the answer quotes the level and target_percent as decide_level returns them (rel_L2 at 0.003: level 8, 0.3)
        const r = T.decide_level.execute({...V, target: 0.003});
        rec.partial = stream('اختار الوكيل');
        return {text: `اختار الوكيل المستوى ${r.level_chosen_by_agent.replace('level ', '')} للكمية rel_L2 عند الهدف ${r.target_percent}%.`, truncated: false};
      } else if (q.includes('ANSCOOK')) return {text: 'B_nh_cook هو أقرب صنف، والمستوى 6 كافٍ للكمية rel_L2.', truncated: false};
      else if (q.includes('ANSDIGIT')) return {text: '6 هو المستوى الذي اختاره الوكيل للكمية rel_L2 عند الهدف 0.3%.', truncated: false};
      else if (q.includes('ANSSWITCH')) {
        rec.partial = stream('جزء من الجواب بالعربية');
        return {text: 'The agent chose level 8 for rel_L2 at the target 0.3%.', truncated: false};
      } else if (q.includes('ANSEMPTY')) {
        const x = attempt(() => opts.onText({}));
        rec.partial = {threw: x.threw, msg: x.msg, ...last()};
        return {text: 'The agent chose level 8.', truncated: false};
      } else if (q.includes('ANSLONG')) {
        opts.onText({text: 'The agent chose level 8.'});
        return {text: Array.from({length: 60}, (_, k) => `Line ${k + 1} of a long answer.`).join('\n'), truncated: false};
      } else if (q.includes('FAILAR')) {
        opts.onText({text: 'جزء من جواب'});
        throw new Error('boom');
      } else if (q.includes('SLOW')) {
        await new Promise((res) => { window.__release = res; });             // the test clears the conversation meanwhile
        rec.afterClear = attempt(() => T.decide_level.execute(V));
        rec.formAfterClear = form();
        return {text: 'STALE ANSWER OF THE OLD CONVERSATION', truncated: false};
      } else if (q.includes('PROBE')) {
        // S10, every card: after each call, its table, its button and the chat's scroll position (valid and rejected
        // calls of both tools, an input that is not an object, a clamped value, a corner that is not a corner)
        const V = {circle_holes: 1, polygon_holes: 0, outer_vertices: 4, lambda_min: 0.7112, n_stress_singular: 2, aspect: 3, symmetry_bc: 0, bending: 0, qoi: 'rel_L2', target: 0.003};
        const calls = [['corner_exponent', {angle_deg: 90, edge_a: 'clamped', edge_b: 'free'}], ['corner_exponent', {angle_deg: 2, edge_a: 'free', edge_b: 'clamped', nu: 0.495}],
          ['corner_exponent', {angle_deg: -1, edge_a: 'x', edge_b: 'free', nu: 0.7}], ['decide_level', 'decide'], ['decide_level', {...V}], ['decide_level', {...V, aspect: 25}],
          ['decide_level', {circle_holes: 3, polygon_holes: 1, outer_vertices: 5, lambda_min: 0.01, n_stress_singular: 5, aspect: 25, symmetry_bc: 1, bending: 1, qoi: 'energy', target: 0.001}],
          ['decide_level', {...V, n_stress_singular: 1, lambda_min: 2}], ['corner_exponent', {angle_deg: 180, edge_a: 'free', edge_b: 'free'}],
          ['decide_level', {...V, qoi: 'stress_L2', target: 0.01, bending: 1}],
          ['decide_level', {...V}]];   // last: back to rel_L2 at 0.3%, the state the From memory checks below are written for
        const ch = document.getElementById('chat');
        rec.probe = calls.map(([name, inp]) => {
          const r = attempt(() => T[name].execute(inp)), w = [...ch.querySelectorAll('.tool')].pop();
          return {name, inp, ...r, state: w.dataset.state, sum: w.querySelector('summary').textContent,
            rows: [...w.querySelectorAll('tr')].map((x) => [...x.children].map((c) => c.textContent)),
            btn: [...w.querySelectorAll('button')].map((x) => [x.textContent, x.getAttribute('aria-label')]),
            scroll: {top: ch.scrollTop, client: ch.clientHeight, height: ch.scrollHeight}};
        });
      } else if (q.includes('AFTER')) {
        // S10: an input that is not an object, a field name of 51 letters without an underscore, and two calls whose card
        // cannot be drawn (their inputs refuse to list their keys): the tool must return and throw as without a card
        const noKeys = (o) => new Proxy(o, {ownKeys: () => { throw new Error('no keys'); }});
        rec.nonObj = attempt(() => T.corner_exponent.execute('angle 90'));
        rec.longKey = attempt(() => T.corner_exponent.execute({angle_deg: 90, edge_a: 'clamped', edge_b: 'free', averyveryverylongfieldnamethathasnounderscoresatall: 1}));
        rec.cardOk = attempt(() => T.corner_exponent.execute(noKeys({angle_deg: 90, edge_a: 'clamped', edge_b: 'free'})));
        rec.cardErr = attempt(() => T.corner_exponent.execute(noKeys({angle_deg: 0, edge_a: 'free', edge_b: 'free'})));
      }
      opts.onText({text: 'partial'});
      return {text: 'answer to ' + q.slice(0, 12), truncated: false};
    };
    window.claude = {use: (name) => Promise.resolve(name === 'sample' ? fake : null)};
  });
  await p.goto('http://localhost:8765/index.html');
  await p.waitForSelector('#app:not([hidden])', {timeout: 60000});
  await p.click('#m-say');
  const ask = async (text, n) => {
    await p.fill('#say', text); await p.click('#send');
    await p.waitForFunction((k) => window.__calls.length === k && !document.getElementById('send').disabled, n);
    return p.evaluate((k) => window.__calls[k - 1], n);
  };
  const seen = (d, what) => {
    const {inp, r, form, direct} = d;
    const lvlText = direct.level === '>8' ? 'Finer than 8' : 'Level ' + direct.level;
    check(form.lvl === lvlText, `${what}: page level equals AgentCore.decide`, [form.lvl, direct.level]);
    check(r.level_chosen_by_agent === (direct.level === '>8' ? 'finer than level 8' : 'level ' + direct.level), `${what}: tool level equals AgentCore.decide`, r.level_chosen_by_agent);
    check(JSON.stringify(r.nearest_classes) === JSON.stringify(direct.near), `${what}: neighbours equal AgentCore.decide`, [r.nearest_classes, direct.near]);
    for (const [k, id] of [['circle_holes', 'ch'], ['polygon_holes', 'ph'], ['outer_vertices', 'ov'], ['n_stress_singular', 'ns'], ['symmetry_bc', 'sy'], ['bending', 'be']]) {
      check(form[id] === String(+inp[k]), `${what}: form ${k} equals the tool input`, [form[id], inp[k]]);
    }
    check(+form.lm === +inp.lambda_min, `${what}: form lambda_min equals the tool input`, [form.lm, inp.lambda_min]);
    check(Math.abs(Math.exp(+form.as) - inp.aspect) <= 1e-12 * inp.aspect, `${what}: form aspect equals the tool input`, [Math.exp(+form.as), inp.aspect]);
    check(form.q === inp.qoi && +form.t === +inp.target, `${what}: form quantity and target equal the tool input`, [form.q, form.t]);
    check(JSON.stringify(r.notes) === '[]', `${what}: no notes`, r.notes);
  };

  // turn 1 and 2: rel_L2 at 0.3 %, where the level depends on the features (tension 8, load across 6)
  const t1 = await ask('TURN1 A plate three times as long as high, clamped left, pulled right, one hole; displacement within 0.3%.', 1);
  check(t1.n === 1 && t1.first.startsWith('You help an engineer'), 'turn 1: one message with the rules first', [t1.n, t1.first]);
  check(t1.c1.exponent === 0.7112 && t1.c1.angle_deg_used === 90 && t1.c1.nu_used === 0.3 && !('warning' in t1.c1), 'clamped-free 90 deg = 0.7112', t1.c1);
  check(t1.c2.exponent === null, 'free-free 90 deg has no singular exponent', t1.c2);
  seen(t1.d, 'turn 1');
  check(JSON.stringify(t1.d.r.features_used) === JSON.stringify({circle_holes: 1, polygon_holes: 0, outer_vertices: 4, lambda_min: 0.7112,
    n_stress_singular: 2, aspect: 3, symmetry_bc: 0, bending: 0}), 'turn 1: features_used are the inputs without float noise (aspect 3, not 3.000000000000001)', t1.d.r.features_used);
  const t2 = await ask('TURN2 The same plate with the load across its free end.', 2);
  check(t2.n === 3, 'turn 2 carries the history (3 messages)', t2.n);
  seen(t2.d, 'turn 2');
  check(t1.d.direct.level === 8 && t2.d.direct.level === 6, 'discriminating scenario: tension level 8, load across level 6', [t1.d.direct.level, t2.d.direct.level]);

  // S10: one card per tool call, above the answer; collapsed: state, tool and short result; opened: a table of the
  // inputs and the result (no raw JSON); after a decision, a button puts that call's values back into By features
  const cards = () => p.evaluate(() => [...document.querySelectorAll('#chat .tool')].map((w) => ({state: w.dataset.state, dir: w.dir,
    open: w.querySelector('details').open, sum: w.querySelector('summary').textContent,
    rows: [...w.querySelectorAll('tr')].map((r) => [...r.children].map((c) => c.textContent)), btn: w.querySelectorAll('button').length})));
  const k2 = await cards();
  const order = await p.evaluate(() => [...document.getElementById('chat').children].map((c) => c.className));
  check(JSON.stringify(order) === JSON.stringify(['msg me', 'tool', 'tool', 'tool', 'msg bot', 'msg me', 'tool', 'tool', 'tool', 'tool', 'msg bot']),
    'cards: one per call (two corner look-ups and one decision per turn, then the all-fields decision of turn 2), between the question and the answer', order);
  check(k2.every((c) => c.state === 'finished' && c.dir === 'ltr' && !c.open), 'cards: all done, left to right, collapsed', k2.map((c) => [c.state, c.dir, c.open]));
  check(k2[0].sum === 'Done · Corner look-up: 90°, clamped/free → exponent 0.7112', 'card: clamped-free corner summary', k2[0].sum);
  check(k2[1].sum === 'Done · Corner look-up: 90°, free/free → no singular exponent below 2', 'card: free-free corner summary', k2[1].sum);
  check(k2[2].sum === "Done · Agent's decision: rel_L2 within 0.3% → level 8" && k2[5].sum === "Done · Agent's decision: rel_L2 within 0.3% → level 6",
    'card: decision summaries give the quantity, the target in percent and the level of each turn', [k2[2].sum, k2[5].sum]);
  const r2 = k2[2].rows, cell = (rows, k) => (rows.find((r) => r[0] === k) || [])[1];
  check(r2[0][0] === 'Asked' && cell(r2, 'bending') === '0' && cell(r2, 'qoi') === 'rel_L2' && cell(r2, 'target') === '0.003' &&
    r2.some((r) => r[0] === 'Returned') && cell(r2, 'level_chosen_by_agent') === 'level 8' &&
    cell(r2, 'nearest_classes') === t1.d.r.nearest_classes.join('\n') && cell(r2, 'features_used').includes('aspect: 3') &&
    /^2: [\d.]+; 3: [\d.]+; 4: [\d.]+; 6: [\d.]+; 8: [\d.]+$/.test(cell(r2, 'corrected_predicted_error_percent_by_level')) && cell(r2, 'rare_features') === '—',
    'card table: the inputs as asked, then the result as returned (level, neighbours, features as name: value, errors by level, an empty list as —)', r2);
  check(JSON.stringify(k2.map((c) => c.btn)) === '[0,0,1,0,0,1,1]', 'only decision cards have the Open in By features button', k2.map((c) => c.btn));
  // list items stand on their own lines: the notes and rare features of the all-fields decision
  const rO = k2[6].rows, oR = t2.odd.r, oRare = oR.rare_features.map((x) => Object.entries(x).map(([k, v]) => `${k}: ${v}`).join('; ')).join('\n');
  check(oR.notes.length === 2 && oR.rare_features.length >= 2 && cell(rO, 'notes') === oR.notes.join('\n') && cell(rO, 'rare_features') === oRare,
    'card table: notes and rare features one per line', [cell(rO, 'notes'), cell(rO, 'rare_features'), oR.notes, oR.rare_features]);
  const look = await p.evaluate(() => {
    // (a closed <details> keeps its content laid out but not rendered, so visibility is read with checkVisibility())
    const w = [...document.querySelectorAll('#chat .tool')], d = w.map((x) => x.querySelector('details')), tb = (k) => w[k].querySelector('table');
    const closed = {vis: tb(0).checkVisibility(), card: d[0].offsetHeight};
    d[0].open = true; const open = {vis: tb(0).checkVisibility(), h: tb(0).offsetHeight, card: d[0].offsetHeight}; d[0].open = false;
    const rare = [...w[6].querySelectorAll('td.k')].find((td) => td.textContent === 'rare_features').nextElementSibling;
    const sm = w[0].querySelector('summary'); sm.focus({focusVisible: true}); const ring = getComputedStyle(sm); const focusRing = [ring.outlineStyle, ring.outlineWidth];
    return {closed, open, other: tb(1).checkVisibility(), ws: getComputedStyle(document.querySelector('#chat .tool td.v')).whiteSpace,
      rareWbr: rare.querySelectorAll('wbr').length, rareUnderscores: (rare.textContent.match(/_/g) || []).length,
      digits: getComputedStyle(document.querySelector('#chat .tool table')).fontVariantNumeric, focusRing,
      aria: [...document.querySelectorAll('#chat .tool button')].map((x) => x.getAttribute('aria-label')),
      off: [...document.querySelectorAll('#chat .tool button')].map((x) => x.disabled)};
  });
  check(!look.closed.vis && !look.other && look.open.vis && look.open.h > 0 && look.open.card >= look.closed.card + look.open.h, 'a closed card hides its table, an opened one shows it', look);
  check(look.ws === 'pre-line', 'the value cell keeps line breaks (white-space: pre-line)', look.ws);
  check(look.rareUnderscores > 0 && look.rareWbr === look.rareUnderscores, 'a value cell breaks after each underscore too (one <wbr> per underscore)', [look.rareWbr, look.rareUnderscores]);
  check(look.digits === 'normal', 'card tables use normal figures (tabular figures widen the hyphen in stress-singular)', look.digits);
  check(look.focusRing[0] === 'solid' && look.focusRing[1] === '3px', 'a focused card summary has the page focus ring (3px solid)', look.focusRing);
  check(look.aria[0] === 'Open in By features: rel_L2 within 0.3% → level 8' && look.aria[1] === 'Open in By features: rel_L2 within 0.3% → level 6',
    'the button names its decision (aria-label)', look.aria);
  // the newest card and "Thinking…" stay in view; card buttons are disabled while an answer runs, enabled after it
  check(t2.view.top > 0 && t2.view.bottomIn && t2.view.text === 'Thinking…', 'after the first card of turn 2 the chat is scrolled to its end ("Thinking…" in view)', t2.view);
  check(JSON.stringify(t1.btnOff) === '[true]' && JSON.stringify(t2.btnOff) === '[true,true]' && JSON.stringify(look.off) === '[false,false,false]',
    'card buttons: disabled while an answer runs (a new one and an earlier one), enabled when it is complete', [t1.btnOff, t2.btnOff, look.off]);
  // the turn-1 button restores all ten of turn 1's values, although the last decision of turn 2 changed every one of them
  const F = ['ch', 'ph', 'ov', 'ns', 'lm', 'as', 'sy', 'be', 'q', 't'];
  check(F.every((k) => t2.odd.form[k] !== t1.d.form[k]) && t2.odd.form.lvl !== t1.d.form.lvl, 'the all-fields decision changed all ten fields and the level', [t2.odd.form, t1.d.form]);
  await p.evaluate(() => document.querySelectorAll('#chat .tool')[2].querySelector('button').click());
  const afterBtn = await p.evaluate(() => { const $ = (id) => document.getElementById(id);
    return {form: {ch: $('f-ch').value, ph: $('f-ph').value, ov: $('f-ov').value, ns: $('f-ns').value, lm: $('f-lm').value, as: $('f-as').value,
      sy: $('f-sy').value, be: $('f-be').value, q: $('q').value, t: $('t').value, lvl: $('lvl').textContent},
      mode: $('m-new').getAttribute('aria-pressed'), focus: document.activeElement && document.activeElement.id}; });
  check(JSON.stringify(afterBtn.form) === JSON.stringify(t1.d.form) && afterBtn.form.lvl === 'Level 8' && afterBtn.mode === 'true' && afterBtn.focus === 'f-ch',
    'Open in By features: all ten of turn 1 values back in the form, level 8, By features mode, focus on the first field', [afterBtn, t1.d.form]);
  // S3: a later accepted decision of the same answer lists the earlier ones (quantity, target in percent, level, in
  // order) and the page shows it; the first decision of an answer lists none, also after a decision in an earlier answer
  const EA = 'earlier_decisions_in_this_answer', pick = (r) => ({quantity: r.quantity, target_percent: r.target_percent, level_chosen_by_agent: r.level_chosen_by_agent});
  check(!(EA in t1.d.r) && !(EA in t2.d.r), 'the first decision of an answer lists no earlier decisions (also in the second answer)', [Object.keys(t1.d.r), Object.keys(t2.d.r)]);
  check(JSON.stringify(t2.odd.r[EA]) === JSON.stringify([{quantity: 'rel_L2', target_percent: 0.3, level_chosen_by_agent: 'level 6'}]) &&
    JSON.stringify(t2.odd.r[EA]) === JSON.stringify([pick(t2.d.r)]), 'the second decision of an answer lists the first one: quantity, target in percent, level', t2.odd.r[EA]);
  // (both decisions of turn 2 give level 6, so the latest one is told apart by its quantity and target)
  check(t2.d.form.q === 'rel_L2' && +t2.d.form.t === 0.003 && t2.odd.form.q === 'energy' && +t2.odd.form.t === 0.001 &&
    t2.odd.form.lvl === (t2.odd.direct.level === '>8' ? 'Finer than 8' : 'Level ' + t2.odd.direct.level),
    'after two decisions the page shows the latest one: its quantity, its target and its level from AgentCore.decide', [t2.d.form, t2.odd.form, t2.odd.direct.level]);
  check(cell(rO, EA) === 'quantity: rel_L2; target_percent: 0.3; level_chosen_by_agent: level 6', 'card table: the earlier decision on one line, as name: value', cell(rO, EA));
  await p.click('#m-say');

  // tool errors (F3, F4) and the edge cases of the lookup
  const e = await ask('ERRORS', 3);
  const C = e.corner, D = e.decide;
  // every rejected call has its own red card with the error; every accepted one a done card
  const kE = (await cards()).slice(k2.length);
  const nThrown = Object.values(C).filter((x) => x.threw).length + Object.values(D).filter((x) => x.threw).length;
  const nCalls = Object.keys(C).length + Object.keys(D).length + 3;          // + strings, wide, sharp: three valid decisions
  check(kE.length === nCalls && kE.filter((c) => c.state === 'error').length === nThrown && nThrown > 20,
    'errors turn: one card per call, a Rejected card for each rejected call', [kE.length, nCalls, kE.filter((c) => c.state === 'error').length, nThrown]);
  check(kE.filter((c) => c.state === 'error').every((c) => c.sum.startsWith('Rejected · ') && !/: (corner_exponent|decide_level): /.test(c.sum) &&
    c.rows.some((r) => r[0] === 'Error') && c.rows.some((r) => r[0] === 'message' && /^(corner_exponent|decide_level): /.test(r[1])) && c.btn === 0),
    'Rejected cards: state word, the message without the repeated tool name (in full in the table), no button', kE.filter((c) => c.state === 'error').slice(0, 2));
  // a Rejected one-liner is the whole message, or its start cut after a whole word (at most 160 characters) and marked …
  const lines = kE.filter((c) => c.state === 'error').map((c) => [c.sum.replace(/^Rejected · [^:]+: /, ''), cell(c.rows, 'message').replace(/^(corner_exponent|decide_level): /, '')]);
  const cutOk = ([l, m]) => (l === m && m.length <= 160) || (m.length > 160 && l.endsWith('…') && l.length <= 161 && m.startsWith(l.slice(0, -1)) && /\S$/.test(l.slice(0, -1)) && /\s/.test(m[l.length - 1]));
  check(lines.every(cutOk) && lines.some(([l]) => l.endsWith('…')), 'Rejected summaries: cut after a whole word with … when longer than 160 characters', lines.filter((x) => !cutOk(x)));
  check([...k2, ...kE].every((c) => c.rows.every((r) => r[0] === 'message' || !/[{}"]/.test(r.join(' ')))), 'card tables show no raw JSON (every card; an error message as the tool wrote it)',
    [...k2, ...kE].flatMap((c) => c.rows).filter((r) => r[0] !== 'message' && /[{}"]/.test(r.join(' '))));
  // a Rejected card is red (border and state word, the page's --bad colour); a field name breaks only at its underscores
  const red = await p.evaluate(() => { const w = document.querySelector('#chat .tool[data-state=error]'), probe = document.createElement('span');
    probe.style.color = 'var(--bad)'; document.body.appendChild(probe); const bad = getComputedStyle(probe).color; probe.remove();
    return {border: getComputedStyle(w).borderTopColor, label: getComputedStyle(w.querySelector('summary b')).color, bad}; });
  check(red.border === red.bad && red.label === red.bad, 'a Rejected card is red (border and state word)', red);
  const wb = await p.evaluate(() => [...document.querySelectorAll('#chat .tool td.k')].find((td) => td.textContent === 'n_stress_singular').querySelectorAll('wbr').length);
  check(wb === 2, 'a field name breaks only at its underscores (n_stress_singular has two <wbr>)', wb);
  // and nowhere else: in an opened card at the chat's width, no piece of a field name between two underscores runs over
  // two lines (a piece split inside a word has two line boxes), and the cells keep word-break normal
  const splitCheck = () => p.evaluate(() => {
    const out = [], ws = [];
    for (const w of document.querySelectorAll('#chat .tool')) {
      const d = w.querySelector('details'), was = d.open; d.open = true;
      for (const td of w.querySelectorAll('td.k:not(.long)')) {
        ws.push(getComputedStyle(td).wordBreak);
        for (const n of td.childNodes) if (n.nodeType === 3) { const r = document.createRange(); r.selectNodeContents(n); const k = r.getClientRects().length; if (k !== 1) out.push([n.textContent, k]); }   // 0: not shown, 2+: split
      }
      d.open = was;
    }
    return {out, n: ws.length, ws: [...new Set(ws)]};
  });
  const split = await splitCheck();
  check(split.n > 100 && split.out.length === 0 && JSON.stringify(split.ws) === '["normal"]', 'no part of a field name is split inside a word (only at underscores) and every part is shown, in every opened card', split);
  // what Claude gets is what the tools give: the thrown message keeps its tool prefix, the results keep exactly their keys
  const thrown = (x, what, ...parts) => check(x.threw && /^(corner_exponent|decide_level): /.test(x.msg) && parts.every((s) => x.msg.includes(s)), `${what} throws with ${JSON.stringify(parts)}`, x);
  const KEYS = 'level_chosen_by_agent,quantity,target_percent,features_used,nearest_classes,corrected_predicted_error_percent_by_level,correction_factor,bias,safety,memory_classes,rare_features,unreliable_neighbours,record_in_round_NB,notes';
  check(Object.keys(t1.d.r).join() === KEYS &&
    Object.keys(t1.c1).join() === 'angle_deg_used,nu_used,exponent,note', 'tool results keep exactly their keys', [Object.keys(t1.d.r), Object.keys(t1.c1)]);
  check(Object.keys(e.sharp.r).join() === KEYS + ',' + EA && Object.keys(t2.odd.r).join() === KEYS + ',' + EA,
    'a later decision of the same answer has exactly the keys of the first one plus earlier_decisions_in_this_answer at the end', [Object.keys(e.sharp.r), Object.keys(t2.odd.r)]);
  for (const k of ['a0', 'a365', 'aNaN', 'aInf', 'aWord']) thrown(C[k], 'corner_exponent ' + k, 'angle_deg must be a number in (0, 360]');
  thrown(C.roller, 'corner_exponent roller', 'edge_a must be "free", "clamped" or "symmetry"');
  for (const k of ['nu05', 'nuNeg', 'nuBool']) thrown(C[k], 'corner_exponent ' + k, 'nu must be a number in [0, 0.5)');
  thrown(C.three, 'corner_exponent with three problems', 'angle_deg must', 'edge_a must', 'nu must', 'Correct the call');
  const ok = (x, what, want) => check(!x.threw && Object.entries(want).every(([k, v]) => JSON.stringify(x.value[k]) === JSON.stringify(v)), what, x);
  ok(C.snap92, '92 deg snaps to 90', {angle_deg_used: 90, nu_used: 0.3, exponent: 0.7112});
  check(!C.snap92.threw && !('warning' in C.snap92.value), '92 deg: no warning', C.snap92);
  ok(C.str270, "angle '270' as a string", {angle_deg_used: 270, exponent: 0.5445});
  ok(C.same180, '180 deg free/free is not a corner', {angle_deg_used: 180, exponent: null, note: 'not a corner'});
  ok(C.same178, '178 deg clamped/clamped snaps to 180: not a corner', {angle_deg_used: 180, exponent: null, note: 'not a corner'});
  ok(C.diff180, '180 deg clamped/free is a corner', {angle_deg_used: 180, exponent: 0.5});
  ok(C.cc360, 'clamped/clamped 360 = 0.5 (double root)', {exponent: 0.5});
  ok(C.ss270, 'symmetry/symmetry 270 = 1/3 (double root)', {exponent: 0.3333});
  ok(C.ss360, 'symmetry/symmetry 360 = 0.5 (double root)', {exponent: 0.5});
  ok(C.nu032, 'nu 0.32 uses 0.3 without warning', {nu_used: 0.3, exponent: 0.7112, warning: undefined});
  ok(C.nu02, 'nu 0.2 uses 0.3', {nu_used: 0.3});
  check(!C.nu02.threw && /more than 0\.05/.test(C.nu02.value.warning || ''), 'nu 0.2 warns', C.nu02);
  ok(C.nu0495, 'nu 0.495 uses 0.45', {nu_used: 0.45, exponent: 0.6216});
  check(!C.nu0495.threw && /0\.49 or above/.test(C.nu0495.value.warning || ''), 'nu 0.495 warns', C.nu0495);
  check(!C.nu049.threw && /0\.49 or above/.test(C.nu049.value.warning || ''), 'nu 0.49 warns', C.nu049);
  check(C.hex.threw && /angle_deg/.test(C.hex.msg || ''), 'a hexadecimal angle string is rejected', C.hex);
  check(!C.deg4.threw && C.deg4.value.angle_deg_used === 5 && /starts at 5 degrees/.test(C.deg4.value.warning || ''), 'an angle below 5 degrees warns', C.deg4);
  ok(C.nuStr, "nu '0.45' as a string", {nu_used: 0.45, exponent: 0.6216, warning: undefined});
  ok(C.a1, '1 deg is looked up at 5 deg', {angle_deg_used: 5});
  check(!C.a1.threw && /starts at 5 degrees/.test(C.a1.value.warning || ''), '1 deg warns', C.a1);
  const want = {frac: ['circle_holes must be an integer >= 0'], neg: ['polygon_holes must be an integer >= 0'], ov2: ['outer_vertices must be at least 3'],
    lm0: ['lambda_min must be in (0, 2]'], lm25: ['lambda_min must be in (0, 2]'], as05: ['aspect must be a number >= 1'], asMissing: ['aspect must be a number >= 1', 'got nothing'],
    beTrue: ['bending must be 0 or 1, got true'], sy2: ['symmetry_bc must be 0 or 1'], beWord: ['bending must be 0 or 1'], qoi: ['qoi must be one of'],
    t002: ['target must be one of 0.01, 0.003, 0.001'], nsNoLm: ['needs lambda_min < 1'], lmNoNs: ['needs n_stress_singular >= 1'],
    three: ['outer_vertices must be at least 3', 'bending must be 0 or 1', 'target must be one of', 'Nothing was changed on the page']};
  for (const [k, parts] of Object.entries(want)) { thrown(D[k], 'decide_level ' + k, ...parts); check(D[k].unchanged, `decide_level ${k} leaves the page unchanged`); }
  seen(e.strings, "decide_level with '1' / '0' strings");
  const w = e.wide;
  check(w.r.notes.length === 1 && /above the largest aspect ratio of the page, 9\.97/.test(w.r.notes[0]), 'aspect 25 is clamped and said so', w.r.notes);
  check(Math.abs(w.r.features_used.aspect - Math.exp(2.3)) < 1e-9 && +w.form.as === 2.3, 'aspect 25 decided as exp(2.3)', [w.r.features_used.aspect, w.form.as]);
  check(w.r.features_used.aspect === 9.97418245481, 'aspect 25: features_used.aspect is exp(2.3) to 12 significant digits, 9.97418245481', w.r.features_used.aspect);
  const lvlOf = (d) => (d.direct.level === '>8' ? 'Finer than 8' : 'Level ' + d.direct.level);
  check(w.form.lvl === lvlOf(w) && JSON.stringify(w.r.nearest_classes) === JSON.stringify(w.direct.near), 'aspect 25: page level equals AgentCore.decide at exp(2.3)', [w.form.lvl, w.direct]);
  const s = e.sharp;
  check(s.r.notes.length === 1 && /below the smallest value of the page, 0\.02/.test(s.r.notes[0]) && +s.form.lm === 0.02 && s.r.features_used.lambda_min === 0.02,
        'lambda_min 0.01 is clamped to 0.02 and said so', [s.r.notes, s.form.lm]);
  check(s.form.lvl === lvlOf(s) && JSON.stringify(s.r.nearest_classes) === JSON.stringify(s.direct.near), 'lambda_min 0.01: page level equals AgentCore.decide at 0.02', [s.form.lvl, s.direct]);
  // S3: the 15 rejected decide_level calls before them are not decisions
  check(Object.values(D).filter((x) => x.threw).length === 15 && Object.values(C).filter((x) => x.threw).length === 11 &&
    !(EA in e.strings.r) && JSON.stringify(w.r[EA]) === JSON.stringify([pick(e.strings.r)]) && JSON.stringify(s.r[EA]) === JSON.stringify([pick(e.strings.r), pick(w.r)]),
    'rejected calls are not decisions: after 15 rejected decide_level calls (and 11 rejected corner look-ups) the first accepted one lists none, the next ones list the accepted ones before them in order', [e.strings.r[EA], w.r[EA], s.r[EA]]);

  // F9: an answer of a conversation cleared while it was running is neither shown nor kept, and its tools do nothing
  const formBefore = await p.evaluate(() => document.getElementById('f-lm').value + '|' + document.getElementById('lvl').textContent);
  await p.fill('#say', 'SLOW'); await p.click('#send');
  await p.waitForFunction(() => window.__calls.length === 4 && typeof window.__release === 'function');
  await p.click('#clear');
  await p.evaluate(() => window.__release());
  await p.waitForFunction(() => !document.getElementById('send').disabled);
  const slow = await p.evaluate(() => window.__calls[3]);
  check(slow.n === 7, 'the slow question was sent with the old history (7 messages)', slow.n);
  check(slow.afterClear.threw && /new conversation/.test(slow.afterClear.msg), 'a tool of the cleared conversation throws', slow.afterClear);
  check(slow.formAfterClear.lm + '|' + slow.formAfterClear.lvl === formBefore, 'a tool of the cleared conversation does not change the page', [slow.formAfterClear, formBefore]);
  const chat1 = await p.evaluate(() => [...document.querySelectorAll('#chat .msg')].map((m) => m.textContent));
  check(chat1.length === 0, 'the cleared chat stays empty', chat1);
  check(await p.evaluate(() => document.querySelectorAll('#chat .tool').length) === 0, 'a tool call of the cleared conversation adds no card', null);
  const after = await ask('AFTER the reset, a new question', 5);
  check(after.n === 1, 'the new conversation starts without the old history (1 message)', after.n);
  // S10: an input that is not an object, a long field name without underscores, a card whose own code fails
  const kA = await cards();
  check(kA.length === 4 && JSON.stringify(kA[0].rows.slice(0, 2)) === '[["Asked"],["input","angle 90"]]', 'an input that is not an object is shown as input in the Asked table', kA.map((c) => c.rows.slice(0, 2)));
  check(!after.longKey.threw && JSON.stringify(after.cardOk) === JSON.stringify({threw: false, value: t1.c1}) && after.cardErr.threw && after.cardErr.msg === C.a0.msg,
    'a card whose own code fails changes neither the result nor the error of the tool call', [after.longKey, after.cardOk, after.cardErr]);
  const noteA = await p.evaluate(() => [...document.querySelectorAll('#chat .tool')].map((w) => [w.dataset.state, (w.querySelector('p.note') || {}).textContent || '']));
  check(noteA.length === 4 && noteA[0][1] === '' && noteA[1][1] === '' && noteA[2][0] === 'finished' && noteA[3][0] === 'error' &&
    noteA.slice(2).every(([, n]) => n === 'This card could not be drawn in full (no keys); the tool call itself is not affected.'), 'a card whose own code fails says so in a note', noteA);
  const wideA = await p.evaluate(() => {
    const c = document.getElementById('chat'), d = c.querySelectorAll('details'); d.forEach((x) => (x.open = true));
    const td = [...c.querySelectorAll('.tool td.k')], ow = (t) => getComputedStyle(td.find((x) => x.textContent === t)).overflowWrap;
    const r = {sw: c.scrollWidth, cw: c.clientWidth, long: ow('averyveryverylongfieldnamethathasnounderscoresatall'), normal: ow('angle_deg')};
    d.forEach((x) => (x.open = false)); return r; });
  check(wideA.sw <= wideA.cw && wideA.long === 'anywhere' && wideA.normal === 'normal', 'a field name of more than 24 letters without an underscore may break anywhere: the chat gets no wider', wideA);
  const chat2 = await p.evaluate(() => [...document.querySelectorAll('#chat .msg')].map((m) => m.className + ': ' + m.textContent));
  check(chat2.length === 2 && !chat2.join(' ').includes('STALE'), 'the new chat has only the new question and its answer', chat2);

  // S2: the answer comes in the engineer's language; direction and lang follow the share of right-to-left words
  check(after.lang === true, 'the rules ask Claude to answer in the language the engineer writes in', after.lang);
  check(after.latest === true, "the rules: the answer's language is that of the engineer's latest message, judged by its sentences", after.latest);
  check(after.nums === true, 'the rules: copy every number with the digits 0-9 and a decimal point (also from other digits or a decimal comma), do not round it or change its value', after.nums);
  check(after.level === true, 'the rules: give the level as the tool returned it, translating only the words', after.level);
  const bubbles = () => p.evaluate(() => [...document.querySelectorAll('#chat .msg')].map((m) => ({cls: m.className, dir: m.dir,
    lang: m.getAttribute('lang'), rtl: m.matches(':dir(rtl)'), text: m.textContent,
    bl: getComputedStyle(m).borderLeftWidth, br: getComputedStyle(m).borderRightWidth})));
  const lastB = async () => (await bubbles()).slice(-1)[0];
  const enB = await bubbles();
  check(enB.length === 2 && enB.every((b) => b.dir === 'ltr' && b.lang === null && !b.rtl), 'English messages: left to right, no lang mark', enB);
  check(enB[1].cls === 'msg bot' && enB[1].bl === '3px' && enB[1].br === '0px', 'a left-to-right answer has its 3 px bar on the left', enB[1]);
  check(await p.evaluate(() => document.getElementById('say').dir) === 'auto', 'the question box follows the direction of what is typed', null);
  const ar = await ask('صفيحة مستطيلة فيها ثقب دائري ARABIC', 6);
  check(ar.partial.dir === 'rtl' && ar.partial.lang === 'ar', 'Arabic text streamed into the answer is right to left, lang ar, at once', ar.partial);
  const arB = (await bubbles()).slice(-2);
  check(arB.length === 2 && arB.every((b) => b.dir === 'rtl' && b.lang === 'ar' && b.rtl), 'Arabic question and answer: right to left, lang ar', arB);
  check(arB[1].text === 'اختار الوكيل المستوى 8 للكمية rel_L2 عند الهدف 0.3%.', 'the page shows the Arabic answer text unchanged', arB[1].text);
  check(arB[1].cls === 'msg bot' && arB[1].br === '3px' && arB[1].bl === '0px', 'a right-to-left answer has its 3 px bar on the right', arB[1]);
  await ask('FAILAR سؤال', 7);
  const [failQ, failB] = (await bubbles()).slice(-2);
  check(failQ.dir === 'rtl' && failQ.lang === 'ar', 'a question with one English and one Arabic word (exactly half right to left): right to left, lang ar', failQ);
  check(failB.cls === 'msg sys' && failB.lang === null && !failB.rtl && /could not be answered \(boom\)/.test(failB.text),
    'an English error after Arabic partial text loses the Arabic mark', failB);
  // (a, e, f, g) questions, shown as typed; their stand-in answers are not checked here
  const question = async (text, n) => { await ask(text, n); return (await bubbles()).slice(-2)[0]; };
  const qa = await question('rel_L2 بدقة 0.3% لصفيحة مستطيلة فيها ثقب دائري', 8);
  check(qa.dir === 'rtl' && qa.lang === 'ar' && qa.rtl, '(a) a question starting with rel_L2, then Arabic: right to left, lang ar', qa);
  const qe = await question('Neo-Hookean FEM: صفيحة مستطيلة مثبتة من اليسار ومسحوبة من اليمين، وأريد rel_L2 بدقة 0.3% من فضلك', 9);
  check(qe.dir === 'rtl' && qe.lang === 'ar' && qe.rtl, '(e) an Arabic question with a few English technical words: right to left, lang ar', qe);
  const qf = await question('ثقب means hole: a plate with one circular hole, clamped on the left and pulled on the right.', 10);
  check(qf.dir === 'ltr' && qf.lang === null && !qf.rtl, '(f) a mostly English question with one Arabic word: left to right, no lang', qf);
  const qg = await question('یک صفحه مستطیلی با یک سوراخ دایره‌ای، از چپ گیردار و از راست کشیده می‌شود', 11);
  check(qg.dir === 'rtl' && qg.lang === '' && qg.rtl, '(g) a Persian question: right to left, lang "" (unknown, not ar)', qg);
  // (b, c, d, h) answers
  await ask('ANSCOOK question', 12);
  const ab = await lastB();
  check(ab.text === 'B_nh_cook هو أقرب صنف، والمستوى 6 كافٍ للكمية rel_L2.' && ab.dir === 'rtl' && ab.lang === 'ar' && ab.rtl, '(b) an answer starting with B_nh_cook, then Arabic: right to left, lang ar', ab);
  await ask('ANSDIGIT question', 13);
  const ac = await lastB();
  check(ac.text.startsWith('6 ') && ac.dir === 'rtl' && ac.lang === 'ar' && ac.rtl, '(c) an answer starting with a digit, then Arabic: right to left, lang ar', ac);
  const d = await ask('ANSSWITCH question', 14);
  const ad = await lastB();
  check(d.partial.dir === 'rtl' && d.partial.lang === 'ar', '(d) the Arabic partial text is right to left, lang ar', d.partial);
  check(ad.text === 'The agent chose level 8 for rel_L2 at the target 0.3%.' && ad.dir === 'ltr' && ad.lang === null && !ad.rtl,
    '(d) the final English answer after Arabic partial text: left to right, lang removed', ad);
  const h = await ask('ANSEMPTY question', 15);
  const ah = await lastB();
  check(h.partial.threw === false && h.partial.text === '' && h.partial.dir === 'auto' && h.partial.lang === null, '(h) onText({}) without text: no exception, an empty bubble', h.partial);
  check(ah.cls === 'msg bot' && ah.text === 'The agent chose level 8.', '(h) the final answer still arrives after onText({})', ah);
  check(h.other === true && h.conflict === false, 'the rules say to quote no other number and keep no contradicting older wording', h);
  check(h.any && h.fallback && h.askLang && h.percent && h.stricter && h.six, 'the rules cover any language, a message without sentences (its own words first), the language of a question, percent (fractions converted), a target stricter than all three, and six listed sentences', h);
  check(h.again, 'rule 3 says to call decide_level again in one answer only for another quantity or target or to correct a call, that the page shows the latest decision and the result lists the earlier ones, that each level is given with its own quantity and target, that a corrected call gives only the corrected result (its level and its notes in place of the earlier ones), and that a correction that changes the features means calling again for every quantity and target already decided with the old ones', h.again);
  check(h.desc, 'the decide_level tool description ends by saying that from the second accepted call of an answer on the result lists the earlier decisions', h.desc);
  check(h.further, 'rule 5: right after the six items, at most two short sentences for each further decision in the same answer (its level with its quantity and target, its reasons and its record)', h.further);
  const qi = await question('לוח מלבני עם חור עגול, קבוע משמאל ונמשך מימין', 16);
  check(qi.dir === 'rtl' && qi.lang === '' && qi.rtl, '(i) a Hebrew question: right to left, lang "" (unknown)', qi);
  const qj = await question('ایک مستطیل پلیٹ جس میں ایک گول سوراخ ہے', 17);
  check(qj.dir === 'rtl' && qj.lang === '' && qj.rtl, '(j) an Urdu question: right to left, lang "" (unknown, not ar)', qj);
  const qk = await question('صفيحة مستطيلة فيها ثقب دائري לוח', 18);
  check(qk.dir === 'rtl' && qk.lang === '' && qk.rtl, '(k) Arabic with one Hebrew word: right to left, lang "" (not every word is Arabic)', qk);
  const ql = await question('بڑا سوراخ ہے', 19);
  check(ql.dir === 'rtl' && ql.lang === '' && ql.rtl, '(l) Urdu with only Urdu-specific letters (ڑ ہ ے): right to left, lang ""', ql);
  await ask('ANSLONG question', 20);
  const sc = await p.evaluate(() => { const c = document.getElementById('chat'); return {top: c.scrollTop, client: c.clientHeight, height: c.scrollHeight}; });
  check(sc.height > sc.client && sc.top + sc.client >= sc.height - 1, 'after a long final answer the chat is scrolled to its end', sc);

  // S10, every card of eleven calls: the table is every input as asked and the whole result as returned (or the tool's full
  // message), the chat is at its end after each card, and every accepted decision has the button with its own label
  const pr = (await ask('PROBE every card', 21)).probe;
  const fmtV = (v) => (v === null || v === undefined ? '—' : Array.isArray(v) ? (v.length ? v.map(fmtV).join('\n') : '—')
    : typeof v === 'object' ? Object.entries(v).map(([k, x]) => `${k}: ${fmtV(x)}`).join('; ') : String(v));
  const wantRows = (r) => [['Asked'], ...Object.entries(r.inp && typeof r.inp === 'object' ? r.inp : {input: r.inp}).map(([k, v]) => [k, fmtV(v)]),
    ...(r.threw ? [['Error'], ['message', r.msg]] : [['Returned'], ...Object.entries(r.value).map(([k, v]) => [k, fmtV(v)])])];
  check(JSON.stringify(pr.map((r) => r.threw)) === '[false,false,true,true,false,false,false,true,false,false,false]', 'probe: eleven calls, three rejected (a bad angle, an input that is not an object, an inconsistent corner count)', pr.map((r) => [r.name, r.threw]));
  const nEarlier = pr.filter((r) => r.name === 'decide_level' && !r.threw).map((r) => (r.value[EA] || []).length);
  check(JSON.stringify(nEarlier) === '[0,1,2,3,4]', 'probe: the five accepted decisions list 0, 1, 2, 3 and 4 earlier decisions (the two rejected ones are not counted)', nEarlier);
  // the order: the last decision lists the four before it, oldest first; the four differ from each other, so any other
  // order fails
  const four = [4, 5, 6, 9].map((i) => JSON.stringify(pick(pr[i].value)));
  check(new Set(four).size === 4 && JSON.stringify((pr[10].value[EA] || []).map((d) => JSON.stringify(d))) === JSON.stringify(four),
    'probe: the last decision lists the four accepted decisions before it in the order they were made (four different decisions)', [pr[10].value[EA], four]);
  check(!pr[1].threw && pr[1].value.warning && !pr[5].threw && pr[5].value.notes.length === 1, 'probe: a corner call with a warning and a decision with a clamped value are among the accepted', [pr[1].value, pr[5].value && pr[5].value.notes]);
  pr.forEach((r, i) => {
    check(JSON.stringify(r.rows) === JSON.stringify(wantRows(r)), `probe call ${i}: the table is every input as asked and the whole result as returned, or the full message`, [r.rows, wantRows(r)]);
    check(r.scroll.height <= r.scroll.client || r.scroll.top + r.scroll.client >= r.scroll.height - 1, `probe call ${i}: the chat is at its end after the card`, r.scroll);
    if (r.name === 'decide_level' && !r.threw) check(r.btn.length === 1 && r.btn[0][0] === 'Open in By features' && r.btn[0][1] === 'Open in By features: ' + r.sum.replace(/^Done · Agent's decision: /, '') &&
      r.btn[0][1].includes(`${r.value.quantity} within ${r.value.target_percent}% → ${r.value.level_chosen_by_agent}`), `probe call ${i}: the button reads Open in By features and its label names this decision`, [r.btn, r.sum]);
    else check(r.btn.length === 0, `probe call ${i}: no button on a corner card or a rejected call`, r.btn);
  });

  const split2 = await splitCheck();
  check(split2.n > 100 && split2.out.length === 0 && JSON.stringify(split2.ws) === '["normal"]', 'the same for every card of the later turns (an input that is not an object, a long name, the probe)', split2);

  // F6, F8: from memory with an empty or unknown name clears the answer; accessible texts
  await p.click('#m-cls');
  const shown = () => p.evaluate(() => ({lvl: document.getElementById('lvl').textContent, why: document.getElementById('why').textContent,
    bars: document.getElementById('bars').children.length, sr: document.getElementById('bars-sr-body').children.length,
    near: document.getElementById('near').children.length, verdict: document.getElementById('verdict-box').hidden,
    srChosen: [...document.querySelectorAll('#bars-sr-body tr')].filter((t) => t.textContent.includes('(chosen)')).length}));
  const full = await shown();
  check(full.bars === 5 && full.sr === 5 && full.near === 3 && full.verdict === false && full.why !== '', 'a random class is shown in full', full);
  for (const name of ['', 'no_such_class']) {
    await p.fill('#cls', name);
    const x = await shown();
    check(x.lvl === '—' && x.why === '' && x.bars === 0 && x.sr === 0 && x.near === 0 && x.verdict === true, `class name ${JSON.stringify(name)} clears the answer`, x);
  }
  await p.fill('#cls', 'B_nh_cook');
  const cook = await shown();
  check(cook.bars === 5 && cook.sr === 5 && cook.near === 3 && cook.verdict === false && cook.srChosen === 1, 'B_nh_cook is shown again, with its chosen level marked once', cook);
  check(JSON.stringify(await p.evaluate(() => [document.getElementById('q').value, document.getElementById('t').value])) === '["rel_L2","0.003"]',
    'the From memory checks run at rel_L2 0.3% (the probe turn ends with that decision)', null);
  const a11y = await p.evaluate(() => ({lm: document.getElementById('f-lm').getAttribute('aria-valuetext'), vlm: document.getElementById('v-lm').textContent,
    as: document.getElementById('f-as').getAttribute('aria-valuetext'), vas: document.getElementById('v-as').textContent,
    live: document.getElementById('lvl').parentElement.getAttribute('aria-live'), role: document.getElementById('bars').getAttribute('role'),
    hidden: document.getElementById('bars').getAttribute('aria-hidden'), cap: document.getElementById('bars-cap').textContent}));
  check(a11y.lm === a11y.vlm && a11y.as === a11y.vas && a11y.live === 'polite' && a11y.role === null && a11y.hidden === 'true' && /target of/.test(a11y.cap),
        'aria-valuetext, aria-live and the screen-reader table', a11y);

  // the page still fits a 400 px screen (the screen-reader table must not widen it)
  const narrow = await b.newPage({viewport: {width: 400, height: 900}});
  narrow.on('pageerror', (x) => errs.push(String(x)));
  await narrow.route(/fonts\.(googleapis|gstatic)\.com/, (r) => r.fulfill({status: 200, contentType: 'text/css', body: ''}));
  await narrow.goto('http://localhost:8765/index.html');
  await narrow.waitForSelector('#app:not([hidden])', {timeout: 60000});
  const sw = await narrow.evaluate(() => document.documentElement.scrollWidth);
  check(sw <= 400, 'the page fits a 400 px width', sw);

  check(errs.length === 0, 'no page errors', errs);
  await b.close();
  console.log(JSON.stringify({turn1: {level: t1.d.direct.level, near: t1.d.direct.near, record: t1.d.r.record_in_round_NB, rare: t1.d.r.rare_features},
    turn2: {level: t2.d.direct.level, near: t2.d.direct.near}, notes_wide: w.r.notes, notes_sharp: s.r.notes,
    corner_error_example: C.three.msg, decide_error_example: D.three.msg}, null, 1));
  if (fails.length) { console.error(`FAIL: ${fails.length} check(s)\n- ` + fails.join('\n- ')); process.exit(1); }
  console.log('PASS: all chat checks');
})().catch((e) => {
  console.error('FAIL: the test stopped: ' + (e && e.stack || e) + (fails.length ? `\nchecks failed before it stopped (${fails.length}):\n- ` + fails.join('\n- ') : ''));
  process.exit(1);
});
