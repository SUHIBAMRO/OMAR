/* The agent's choice of finite-element level, for the browser (30 Dec 2026).
   A port of knowledge.py (_nearest, _predict, choose_level_v2), checked against the Python decisions in
   reference.json by test_core.js. The same file is loaded by index.html and by the test.

   Memory: classes with a feature vector fv (knowledge.fvec) and mean errors per level; calibration (bias, spread)
   per QoI from knowledge.calibration over all held classes. */
(function (root) {
  'use strict';
  const LEVELS = [2, 3, 4, 6, 8];
  const QOIS = ['rel_L2', 'rel_H1', 'energy', 'stress_L2'];

  // knowledge.fvec: [circle holes, polygon holes, outer vertices / 4, lambda_min, stress-singular corners,
  // log(aspect), symmetry bc, bending]
  function fvec(f) {
    return [f.circle_holes, f.polygon_holes, f.outer_vertices / 4, f.lambda_min, f.n_stress_singular,
            Math.log(f.aspect), f.symmetry_bc, f.bending];
  }

  function features(fv) {           // the inverse, for display
    return {circle_holes: fv[0], polygon_holes: fv[1], outer_vertices: Math.round(fv[2] * 4), lambda_min: fv[3],
            n_stress_singular: fv[4], aspect: Math.exp(fv[5]), symmetry_bc: fv[6], bending: fv[7]};
  }

  function index(mem) {
    const recOrder = mem.classes;                                  // record order of the memory
    const byName = new Map(recOrder.map((c, i) => [c.name, Object.assign({rec: i}, c)]));
    const sorted = [...byName.values()].sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    return {mem, byName, sorted, nbOrder: mem.nb_decision_order};
  }

  // knowledge._nearest: standardised distance over the candidate classes (sorted by name), stable order, 3 nearest
  function nearest(ix, fv, exclude, k = 3) {
    const cand = exclude ? ix.sorted.filter((c) => !exclude.has(c.name)) : ix.sorted;
    const n = cand.length, D = 8;
    if (!n) return [];
    const mean = new Array(D).fill(0), sq = new Array(D).fill(0);
    for (const c of cand) for (let j = 0; j < D; j++) mean[j] += c.fv[j];
    for (let j = 0; j < D; j++) mean[j] /= n;
    for (const c of cand) for (let j = 0; j < D; j++) { const x = c.fv[j] - mean[j]; sq[j] += x * x; }
    const sd = sq.map((s) => Math.sqrt(s / n) + 1e-9);
    // a feature on which every candidate has the same value while the problem differs: the standardised distance is
    // then about 1e9 for every class and the ranking is decided by rounding, in Python as here (flagged, not hidden)
    const degenerate = [];
    for (let j = 0; j < D; j++) if (sd[j] < 1e-8 && Math.abs(fv[j] - mean[j]) > 1e-12) degenerate.push(j);
    const d = cand.map((c, i) => {
      let s = 0;
      for (let j = 0; j < D; j++) { const x = (c.fv[j] - fv[j]) / sd[j]; s += x * x; }
      return {c, d: Math.sqrt(s), i};
    });
    d.sort((a, b) => a.d - b.d || a.i - b.i);
    const out = d.slice(0, k).map((o) => o.c);
    out.degenerate = degenerate;
    return out;
  }

  // knowledge._predict after the neighbour search: geometric mean of the neighbours' errors per level (record order)
  function predict(near, qoi) {
    const q = QOIS.indexOf(qoi), byRec = [...near].sort((a, b) => a.rec - b.rec), out = {};
    for (const n of LEVELS) {
      const v = byRec.filter((c) => c.lev[n]).map((c) => c.lev[n][q]);
      if (v.length) {
        let s = 0;
        for (const x of v) s += Math.log(Math.max(x, 1e-30));
        out[n] = Math.exp(s / v.length);
      }
    }
    return out;
  }

  // knowledge.choose_level_v2 after the calibration
  function pick(p, cal, target) {
    const safety = Math.exp(Math.min(Math.max(cal.spread, 0), Math.log(3)));
    const corr = Math.exp(cal.bias) * safety;
    for (const n of Object.keys(p).map(Number).sort((a, b) => a - b)) {
      if (p[n] * Math.exp(cal.bias) * safety <= target) return {level: n, corr};
    }
    return {level: '>8', corr};
  }

  // the whole decision: the class named in `leaveOut` (if any) is removed from the neighbours
  function decide(ix, fv, qoi, target, leaveOut) {
    const near = nearest(ix, fv, leaveOut ? new Set([leaveOut]) : null);
    const p = predict(near, qoi);
    const cal = ix.mem.calibration[qoi];
    const r = pick(p, cal, target);
    return {near, predicted: p, corrected: Object.fromEntries(Object.entries(p).map(([n, v]) => [n, v * r.corr])),
            level: r.level, factor: r.corr, cal, degenerate: near.degenerate};
  }

  // the level a class's own errors call for (the oracle of the experiments)
  function oracle(cls, qoi, target) {
    const q = QOIS.indexOf(qoi);
    for (const n of LEVELS) if (cls.lev[n] && cls.lev[n][q] <= target) return n;
    return null;
  }

  // round NB's stored decision for a new class: the improved growing agent's pick and the oracle
  function nbDecision(ix, name, qoi, target) {
    const s = ix.mem.nb_decisions[name];
    if (!s) return null;
    const k = ix.nbOrder.indexOf(qoi + '@' + target);
    if (k < 0) return null;
    const [p, o] = s.split('|');
    const dec = (ch) => (ch === 'x' ? '>8' : ch === '-' ? null : Number(ch));
    return {pick: dec(p[k]), oracle: dec(o[k])};
  }

  // round NB's scoring: '>8' misses when a coarse level would have met the target; a coarse level misses when its
  // actual error exceeds the target
  function isMiss(cls, qoi, target, level) {
    const o = oracle(cls, qoi, target);
    if (level === '>8') return o !== null;
    return cls.lev[level][QOIS.indexOf(qoi)] > target;
  }

  // round NB's record for one QoI and target (or all with qoi = null): decisions, misses
  function nbRecord(ix, qoi, target) {
    let n = 0, miss = 0, feasible = 0;
    for (const [name] of Object.entries(ix.mem.nb_decisions)) {
      const c = ix.byName.get(name);
      for (const q of qoi ? [qoi] : QOIS) for (const t of target ? [target] : ix.mem.targets) {
        const d = nbDecision(ix, name, q, t);
        n++; miss += isMiss(c, q, t, d.pick) ? 1 : 0; feasible += d.oracle !== null ? 1 : 0;
      }
    }
    return {n, miss, feasible};
  }

  const api = {LEVELS, QOIS, fvec, features, index, nearest, predict, pick, decide, oracle, nbDecision, isMiss, nbRecord};
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.AgentCore = api;
})(typeof window !== 'undefined' ? window : this);
