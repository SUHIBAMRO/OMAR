// Checks agent_core.js against the decisions of knowledge.py stored in reference.json (agent_app_data.py).
//   node test_core.js      -> prints the counts; exits 1 on any difference
const fs = require('fs'), path = require('path');
const A = require('./agent_core.js');
const mem = JSON.parse(fs.readFileSync(path.join(__dirname, 'memory.json')));
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'reference.json')));
const ix = A.index(mem);
let nn = 0, nnBad = 0, d = 0, dBad = 0; const bad = [], degenerate = [];
const t0 = Date.now();
for (const [name, r] of Object.entries(ref.a)) {
  const c = ix.byName.get(name);
  const near = A.nearest(ix, c.fv, new Set([name])).map((x) => x.name);
  const deg = A.nearest(ix, c.fv, new Set([name])).degenerate;
  if (deg.length) { degenerate.push([name, deg, near, r.near]); }
  else { nn++; if (JSON.stringify(near) !== JSON.stringify(r.near)) { nnBad++; if (bad.length < 5) bad.push(['near', name, near, r.near]); } }
  for (const [key, want] of Object.entries(r.pick)) {
    const [q, t] = key.split('@');
    const got = A.decide(ix, c.fv, q, Number(t), name).level;
    d++; if (String(got) !== String(want)) { dBad++; if (bad.length < 10) bad.push(['pick', name, key, got, want]); }
  }
}
const ta = Date.now() - t0;
let bn = 0, bnBad = 0, bd = 0, bdBad = 0;
for (const r of ref.b) {
  const fv = A.fvec(r.features);
  const near = A.nearest(ix, fv, null).map((x) => x.name);
  bn++; if (JSON.stringify(near) !== JSON.stringify(r.near)) { bnBad++; bad.push(['near-new', r.features, near, r.near]); }
  for (const [key, want] of Object.entries(r.pick)) {
    const [q, t] = key.split('@');
    const got = A.decide(ix, fv, q, Number(t), null).level;
    bd++; if (String(got) !== String(want)) { bdBad++; bad.push(['pick-new', key, got, want]); }
  }
}
// round NB's stored decisions are read back as written
let nbChecked = 0;
for (const name of Object.keys(mem.nb_decisions).slice(0, 50)) {
  const x = A.nbDecision(ix, name, 'rel_L2', 0.001); if (!x || !('pick' in x)) throw new Error('nbDecision ' + name); nbChecked++;
}
console.log(`held classes: neighbours ${nn - nnBad}/${nn} equal, decisions ${d - dBad}/${d} equal (${ta} ms)`);
console.log(`flagged as undefined neighbours (a feature only this class has): ${JSON.stringify(degenerate)}`);
if (degenerate.length > 2) bad.push(['too many degenerate classes', degenerate.length]);
// the miss rate of round NB (NBK2 in nb_score.json: 0.0492405683488486) recomputed from the stored decisions
const rec = A.nbRecord(ix, null, null), nbk2 = 0.0492405683488486;
console.log(`round NB record: ${rec.miss} misses in ${rec.n} decisions = ${rec.miss / rec.n} (NBK2 ${nbk2}); feasible ${rec.feasible}`);
if (Math.abs(rec.miss / rec.n - nbk2) > 1e-12 || rec.n !== 48984) bad.push(['NBK2', rec]);
console.log(`new problems: neighbours ${bn - bnBad}/${bn} equal, decisions ${bd - bdBad}/${bd} equal`);
console.log(`round NB stored decisions read: ${nbChecked}`);
if (bad.length) { console.log('first differences:', JSON.stringify(bad.slice(0, 10))); process.exit(1); }
