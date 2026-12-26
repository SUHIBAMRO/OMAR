"""Round CF (26 Dec 2026): a guaranteed miss rate for the agent's choice of FEM level (conformal risk control).

Round NB's improved memory (knowledge.choose_level_v2) picks the coarsest level whose predicted error, corrected by
the median log(actual/predicted) of the classes it holds and multiplied by a safety factor exp(min(spread, ln 3)),
meets the target. Over the 4,082 new classes it missed 10.0% of the feasible decisions, but 46% at rel_L2 0.1% and 67%
at rel_H1 0.3%: one safety factor for every target cannot hold a miss rate.

The conformal agent keeps the memory's predictions and replaces the bias and the safety factor by a margin lam
chosen per (QoI, target) and per decision by conformal risk control (Angelopoulos, Bates, Fisch, Lei and Schuster,
"Conformal risk control", ICLR 2024): with the loss L_c(lam) = 1 if the level picked for calibration class c with
margin lam is a coarse level whose actual error exceeds the target, and its monotone envelope
L~_c(lam) = max over lam' >= lam of L_c(lam'), the margin is the smallest lam with
(n R(lam) + 1) / (n + 1) <= alpha, R = mean of L~ over the n calibration classes. If the calibration classes and the
new class are exchangeable, the expected accuracy miss (a coarse level that does not meet the target) is <= alpha.
Here, as in calibration(), every calibration class is predicted from the other held classes (leave one out) and the
new class from all of them, so the guarantee is the jackknife's (the bound can be exceeded by a small amount); the
score below measures it.

A pick of '>8' (no coarse level is trusted) is never an accuracy miss; when a coarse level would have met the target
it is counted separately as over-conservative. Round NB's 'miss' (both kinds) is reported too.

The calibration set, the held classes and the order are round NB's (knowledge.experiment_m2 with first_new=1157):
for new class k the calibration classes are all classes drawn before X1157 plus the new ones before k. The same pass
recomputes the improved memory's pick and stops if any of the 48,984 differs from knowledge_experiment_nb.json
(that proves the rebuilt knowledge base equals the cluster's).

    python -m omar_pfem.verification_agent.round_cf build              (knowledge base from the stored files)
    python -m omar_pfem.verification_agent.round_cf run [--workers 3] [--limit K]
    python -m omar_pfem.verification_agent.round_cf score
"""
import argparse
import json
import math
import os
import time

import numpy as np

from omar_pfem.verification_agent import knowledge as K

HERE = K.HERE
FIRST_NEW, LAST = 1157, 6156
QOIS = ("rel_L2", "rel_H1", "energy", "stress_L2")
TARGETS = (1e-2, 3e-3, 1e-3)
LEVELS = (2, 3, 4, 6, 8)
ALPHAS = (0.10, 0.05)
KB_FILE = os.path.join(HERE, "knowledge_base_nb_cf.jsonl")
OUT = os.path.join(HERE, "cf_result.json")
NB = os.path.join(HERE, "knowledge_experiment_nb.json")


def build(log=print):
    """knowledge.build() with the cached class features of round NB (round_knb.py does the same)."""
    cache = json.load(open(os.path.join(HERE, "knb_features.json")))
    orig_feat, orig_kb = K.features, K.KB
    K.features = lambda c, p=None: cache[c] if (p is None and c in cache) else orig_feat(c, p)
    K.KB = KB_FILE
    try:
        recs = K.build()
    finally:
        K.features, K.KB = orig_feat, orig_kb
    log(f"built {KB_FILE}: {len(recs)} records")


def _fem():
    return [r for r in (json.loads(l) for l in open(KB_FILE)) if r["kind"] == "fem"]


def loo(fem, qoi, calib, exclude):
    """For every calibration class: predicted (from its 3 nearest held neighbours, itself excluded) and actual errors
    per level. Same neighbours, order and averaging as knowledge.calibration()."""
    cls, pos, F, vals, last = K._index(fem, qoi)
    excl = np.zeros(len(cls), bool)
    for c in exclude:
        if c in pos:
            excl[pos[c]] = True
    P = np.full((len(calib), len(LEVELS)), np.nan)
    A = np.full((len(calib), len(LEVELS)), np.nan)
    for row, c in enumerate(calib):
        if c not in pos:
            continue
        i = pos[c]
        m = ~excl
        m[i] = False
        idx = np.nonzero(m)[0]
        if not len(idx):
            continue
        FS = F[idx]
        sd = np.std(FS, 0) + 1e-9
        d = np.linalg.norm((FS - F[i]) / sd, axis=1)
        near = idx[np.argsort(d, kind="stable")[:3]]
        for j, n in enumerate(LEVELS):
            v = [x for _, x in sorted(kx for jj in near for kx in vals[jj].get(n, []))]
            if v and n in last[i]:
                P[row, j] = math.exp(np.mean(np.log(np.maximum(v, 1e-30))))
                A[row, j] = last[i][n]
    return P, A


def neighbours(fem, calib, exclude, block=400):
    """For every calibration class, its 3 nearest held classes (itself excluded), as knowledge.calibration() finds
    them: standardised feature distance, ties broken by class order (stable sort). Vectorised; the standard deviation
    comes from running sums instead of np.std, so distances can differ from calibration()'s in the last bits; the run
    checks every resulting improved pick against round NB. The neighbours do not depend on the QoI."""
    cls, pos, F, vals, last = K._index(fem, QOIS[0])
    excl = np.zeros(len(cls), bool)
    for c in exclude:
        if c in pos:
            excl[pos[c]] = True
    held = np.nonzero(~excl)[0]
    FH = F[held]
    m = len(held)
    S1, S2 = FH.sum(0), (FH * FH).sum(0)
    where = np.full(len(cls), -1)
    where[held] = np.arange(m)
    out = []
    for b0 in range(0, len(calib), block):
        ix = np.array([pos.get(c, -1) for c in calib[b0:b0 + block]])
        Fi = F[np.where(ix >= 0, ix, 0)]
        mu = (S1[None] - Fi) / (m - 1)
        var = (S2[None] - Fi * Fi) / (m - 1) - mu * mu
        sd = np.sqrt(np.maximum(var, 0.0)) + 1e-9
        X = (FH[None, :, :] - Fi[:, None, :]) / sd[:, None, :]
        Dm = np.sqrt((X * X).sum(-1))
        self_col = where[np.where(ix >= 0, ix, 0)]
        rr = np.nonzero((ix >= 0) & (self_col >= 0))[0]
        Dm[rr, self_col[rr]] = np.inf
        thr = np.partition(Dm, 2, axis=1)[:, 2:3]
        for r, i in enumerate(ix):
            if i < 0:
                out.append(None)
                continue
            cand = np.nonzero(Dm[r] <= thr[r])[0]
            o = cand[np.lexsort((cand, Dm[r, cand]))][:3]
            out.append(held[o])
    return out


def loo_from(fem, qoi, calib, near_all):
    cls, pos, F, vals, last = K._index(fem, qoi)
    P = np.full((len(calib), len(LEVELS)), np.nan)
    A = np.full((len(calib), len(LEVELS)), np.nan)
    for row, (c, near) in enumerate(zip(calib, near_all)):
        if near is None:
            continue
        i = pos[c]
        for j, n in enumerate(LEVELS):
            v = [x for _, x in sorted(kx for jj in near for kx in vals[jj].get(n, []))]
            if v and n in last[i]:
                P[row, j] = math.exp(np.mean(np.log(np.maximum(v, 1e-30))))
                A[row, j] = last[i][n]
    return P, A


def improved_pick(P, A, p_test, target):
    """knowledge.choose_level_v2 from the leave-one-out arrays (median and spread of log(actual/predicted))."""
    ok = ~np.isnan(P) & ~np.isnan(A)
    lr = [math.log(max(a, 1e-30) / p) for a, p in zip(A[ok], P[ok])]
    # calibration() appends level by level within a class, classes in calib order; P/A rows are in calib order and
    # columns in level order, so A[ok] (row-major) is the same sequence
    bias, spread = (float(np.median(lr)), float(np.std(lr))) if lr else (0.0, 0.0)
    safety = math.exp(min(max(spread, 0.0), math.log(3.0)))
    for n in sorted(p_test):
        if p_test[n] * math.exp(bias) * safety <= target:
            return n
    return ">8"


def lam_star(P, A, target):
    """Per calibration class, sup of the margins at which its pick is a coarse level that misses (-inf if none)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.log(target) - np.log(P)                      # level n is admissible for lam <= a_n
    out = np.full(len(P), -np.inf)
    valid = ~np.isnan(P).any(1) & ~np.isnan(A).any(1)
    for r in np.nonzero(valid)[0]:
        best = -np.inf
        for j in range(len(LEVELS)):
            if a[r, j] > best:                              # level j is the pick on (best, a_j]
                if A[r, j] > target:
                    out[r] = a[r, j]
                best = a[r, j]
    return out[valid]


def crc_margin(ls, alpha):
    """Margin with (n R + 1)/(n + 1) <= alpha, R(lam) = mean 1[lam <= lam*_c]; the pick uses lam just above it."""
    n = len(ls)
    m = math.floor(alpha * (n + 1) - 1)                     # allowed number of calibration classes with lam* > lam
    if m < 0:
        return math.inf
    s = np.sort(ls)[::-1]
    if m >= n:
        return -math.inf
    return float(s[m])                                      # lam just above s[m]: at most m classes have lam* >= lam


def conformal_pick(p_test, target, margin):
    """Coarsest level with log(target) - log(predicted) > margin (strict: the envelope loss is 1 at lam = lam*_c,
    so the margin is just above the (m+1)-th largest lam*)."""
    if not np.isfinite(margin) and margin > 0:
        return ">8"
    for n in sorted(p_test):
        if math.log(target) - math.log(p_test[n]) > margin:
            return n
    return ">8"


def _work(args):
    """Worker: all decisions of new classes positions [k0, k1)."""
    k0, k1 = args
    fem = _fem()
    drawn = [c["name"] for c in json.load(open(os.path.join(HERE, "generated_classes.json")))]
    have = {r["class"] for r in fem}
    old = [c for c in drawn[:FIRST_NEW - 1] if c in have]
    new = [c for c in drawn[FIRST_NEW - 1:LAST] if c in have]
    rows = []
    for k in range(k0, min(k1, len(new))):
        cls = new[k]
        mine = {r["level"]: r for r in fem if r["class"] == cls}
        f = mine[min(mine)]["features"]
        later = set(new[k:])
        calib = old + new[:k]
        sec = lambda n: mine[n]["seconds_cpu"] or mine[n]["n_dof"]
        near_all = neighbours(fem, calib, later)
        for q in QOIS:
            if K._index(fem, q)[0] != K._index(fem, QOIS[0])[0]:
                raise SystemExit("STOP: class lists differ between QoIs")
            P, A = loo_from(fem, q, calib, near_all)
            p_test = K._predict(fem, f, q, later)
            for t in TARGETS:
                ok = [n for n in sorted(mine) if mine[n]["errors_mean"][q] <= t]
                oracle = ok[0] if ok else None
                row = {"class": cls, "k": k, "qoi": q, "target": t, "oracle": oracle,
                       "improved": improved_pick(P, A, p_test, t), "n_calib": int(len(calib))}
                ls = lam_star(P, A, t)
                for al in ALPHAS:
                    mg = crc_margin(ls, al)
                    row[f"conformal_{al}"] = conformal_pick(p_test, t, mg)
                    row[f"margin_{al}"] = mg if np.isfinite(mg) else str(mg)
                for name in ["improved"] + [f"conformal_{al}" for al in ALPHAS]:
                    pick = row[name]
                    acc_miss = pick != ">8" and bool(mine[pick]["errors_mean"][q] > t)
                    over = pick == ">8" and oracle is not None
                    row[name + "_acc_miss"] = acc_miss
                    row[name + "_over"] = over
                    row[name + "_regret"] = (sec(pick) / sec(oracle)) if (oracle and pick != ">8" and not acc_miss) else None
                rows.append(row)
    return rows


def run(workers=3, limit=None, log=print):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    if not os.path.exists(KB_FILE):
        raise SystemExit(f"STOP: {KB_FILE} missing; run 'build' first")
    nb = json.load(open(NB))
    n_new = nb["n_classes"]
    total = limit or n_new
    chunks = [(a, min(a + 25, total)) for a in range(0, total, 25)]
    t = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for j, r in enumerate(ex.map(_work, chunks), 1):
            rows += r
            if j % 10 == 0 or j == len(chunks):
                log(f"{j}/{len(chunks)} chunks, {len(rows)} decisions, {time.time() - t:.0f} s")
    # consistency with round NB: every improved pick must be the stored one
    ref = {(r["class"], r["qoi"], r["target"]): r for r in nb["rows"]}
    bad = [(r["class"], r["qoi"], r["target"], r["improved"], ref[(r["class"], r["qoi"], r["target"])]["improved_growing"])
           for r in rows if ref[(r["class"], r["qoi"], r["target"])]["improved_growing"] != r["improved"]
           or ref[(r["class"], r["qoi"], r["target"])]["oracle"] != r["oracle"]]
    if bad:
        json.dump(bad[:200], open(OUT + ".MISMATCH.json", "w"))
        raise SystemExit(f"STOP: {len(bad)} of {len(rows)} decisions differ from round NB (first: {bad[:3]}); "
                         "the rebuilt knowledge base or the reimplementation is not round NB's")
    out = {"n_decisions": len(rows), "n_classes": len({r['class'] for r in rows}), "alphas": ALPHAS,
           "consistency": f"all {len(rows)} improved picks and oracles equal knowledge_experiment_nb.json",
           "seconds": time.time() - t, "rows": rows}
    json.dump(out, open(OUT if not limit else OUT.replace(".json", f"_limit{limit}.json"), "w"), indent=0)
    log(out["consistency"])
    return out


def summary(rows, name):
    def agg(sel):
        rr = [r for r in rows if sel(r)]
        if not rr:
            return None
        reg = [r[name + "_regret"] for r in rr if r[name + "_regret"] is not None]
        feas = [r for r in rr if r["oracle"] is not None]
        return {"n": len(rr), "acc_miss": float(np.mean([r[name + "_acc_miss"] for r in rr])),
                "over_conservative_of_feasible": float(np.mean([r[name + "_over"] for r in feas])) if feas else None,
                "nb_miss_of_feasible": float(np.mean([r[name + "_acc_miss"] or r[name + "_over"] for r in feas])) if feas else None,
                "mean_regret": float(np.mean(reg)) if reg else None, "n_regret": len(reg)}
    out = {"all": agg(lambda r: True)}
    for q in QOIS:
        for t in TARGETS:
            out[f"{q}@{t:g}"] = agg(lambda r, q=q, t=t: r["qoi"] == q and r["target"] == t)
    return out


def score(log=print):
    pre = json.load(open(os.path.join(HERE, "cf_preregistration.json")))
    res = json.load(open(OUT))
    rows = res["rows"]
    if res["n_decisions"] != 48984:
        raise SystemExit("STOP: cf_result.json does not hold the 48,984 decisions")
    S = {name: summary(rows, name) for name in ["improved"] + [f"conformal_{a}" for a in ALPHAS]}
    c10, imp = S["conformal_0.1"], S["improved"]
    tight = ("rel_L2@0.001", "rel_H1@0.003", "energy@0.001")
    big = [g for g, v in c10.items() if g != "all" and v and v["n"] >= 100]
    checks = {
        "CF1": c10["all"]["acc_miss"] <= 0.10,
        "CF2": all(c10[g]["acc_miss"] <= 0.12 for g in big),
        "CF3": all(c10[g]["acc_miss"] < imp[g]["acc_miss"] for g in tight),
        "CF4": c10["all"]["over_conservative_of_feasible"] <= 0.15,
        "CF5": S["conformal_0.05"]["all"]["acc_miss"] <= 0.05}
    H = {}
    for k, v in pre["hypotheses"].items():
        verdict = "TRUE" if checks[k] else "FALSE"
        H[k] = {"statement": v["statement"], "verdict": verdict, "prediction": v["prediction"], "p": v["p"],
                "prediction_confirmed": (verdict == "TRUE") == v["prediction"]}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": S, "hypotheses": H}
    json.dump(out, open(os.path.join(HERE, "cf_score.json"), "w"), indent=1)
    log(json.dumps({k: (v["verdict"], v["prediction_confirmed"]) for k, v in H.items()}))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score"])
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)
    log = lambda s: print(time.strftime("%H:%M:%S"), s, flush=True)
    if a.cmd == "build":
        build(log)
    elif a.cmd == "run":
        run(a.workers, a.limit, log)
    else:
        score(log)


if __name__ == "__main__":
    main()
