"""Round AP (26 Dec 2026): a-priori prediction of a neural operator's accuracy (pre-registration ap_preregistration.json).

Professor Rabczuk's direction A1: tell before training whether an operator will meet a tolerance. Data: the generated
classes of round NB with operator results (nb_runs/final/<class>/{deeponet,transolver_film}_n<N>.json, l2h1 loss,
seed 0, test mean rel_L2 of the paper's evaluation). Features known before any operator is trained:
  n_param        number of class parameters;            aspect      W / H of the generator's text;
  n_holes        number of holes;                       r_min       smallest hole radius / H (0 if none);
  bending        load type other than tension;          nu_max      largest Poisson ratio of the class;
  load_ratio     largest / smallest load of the box;    pilot_max   worst pilot rel_L2 against level 2n;
  ref_level      reference level;                       ref_cost    reference CPU seconds per sample;
  fem2_L2        median test rel_L2 of FEM level 2;     fem2_8      median ratio level 2 / level 8 rel_L2;
  fem2_stress    median test stress_L2 of FEM level 2   (qoi_fem_coarse.json: FEM only, no operator).
Target y = log10 of the test mean rel_L2. Model: ridge regression (alpha = 1) on standardised features, leave-one-
class-out (LOO); baseline: the LOO mean. Intervals: jackknife+ (Barber, Candes, Ramdas, Tibshirani 2021), alpha 0.1.
Learning curve: y = a + b log10 n fitted on n = 100, 250, extrapolated to n = 1000 (DeepONet).

    python -m omar_pfem.verification_agent.round_ap score [--interim]   -> ap_score.json (ap_score_interim.json)
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FINAL = os.path.join(HERE, "nb_runs", "final")
FEATURES = ("n_param", "aspect", "n_holes", "r_min", "bending", "nu_max", "load_ratio", "pilot_max", "ref_level",
            "ref_cost", "fem2_L2", "fem2_8", "fem2_stress")
MIN_CLASSES = 150
ALPHA = 0.1


def features(cls):
    from omar_pfem.verification_agent import dataset_platform as P
    C = P.CLASSES[cls]
    T = json.loads(C["text"]) if isinstance(C["text"], str) else C["text"]
    d0 = C["description"]([(C["box"][k][0] + C["box"][k][1]) / 2 for k in C["names"]])
    holes = T.get("holes", []) or []
    box = C["box"]
    nu = box["nu"][1] if "nu" in box else d0["nu"]
    lr = box["load"][1] / box["load"][0] if "load" in box and box["load"][0] > 0 else 1.0
    pil = json.load(open(os.path.join(HERE, "no_runs", cls, "pilot.json")))
    man = json.load(open(os.path.join(HERE, "no_runs", cls, "manifest.json")))
    q = json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
    l2 = lambda n, m: [r[m] for r in q if r["n"] == n and not r.get("failed")]
    ratio = [a["rel_L2"] / b["rel_L2"] for a in q for b in q
             if a["i"] == b["i"] and a["n"] == 2 and b["n"] == 8 and not a.get("failed") and not b.get("failed")]
    ref = man["reference"]
    pil_rows = [r for r in pil["rows"] if r.get("mesh") == ref["mesh"] and r.get("level") == ref["level"]]
    return {"n_param": len(C["names"]), "aspect": T["W"] / T["H"], "n_holes": len(holes),
            "r_min": min([h.get("r0", 0) for h in holes]) / T["H"] if holes else 0.0,
            "bending": float(T.get("load") != "tension"), "nu_max": float(nu), "load_ratio": float(lr),
            "pilot_max": float(np.log10(max([r["rel_L2_vs_2n"] for r in pil_rows] or [1e-6]))),
            "ref_level": float(ref["level"]), "ref_cost": float(np.log10(man["cpu_seconds_per_sample"])),
            "fem2_L2": float(np.log10(np.median(l2(2, "rel_L2")))), "fem2_8": float(np.log10(np.median(ratio))),
            "fem2_stress": float(np.log10(np.median(l2(2, "stress_L2"))))}


def target(cls, arch, n):
    p = os.path.join(FINAL, cls, f"{arch}_n{n}.json")
    if not os.path.exists(p):
        return None
    r = json.load(open(p))
    v = r.get("qoi_summary", {}).get("rel_L2", {}).get("mean")
    return float(np.log10(v)) if v and np.isfinite(v) and not r.get("diverged") else None


def dataset(arch, n):
    X, y, names = [], [], []
    for d in sorted(glob.glob(os.path.join(FINAL, "*_generated"))):
        cls = os.path.basename(d)
        t = target(cls, arch, n)
        if t is None:
            continue
        try:
            f = features(cls)
        except (FileNotFoundError, KeyError, ValueError):
            continue
        if all(np.isfinite(list(f.values()))):
            X.append([f[k] for k in FEATURES])
            y.append(t)
            names.append(cls)
    return np.array(X), np.array(y), names


def ridge_fit(X, y, alpha=1.0):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (y - y.mean()))
    return lambda Xn: y.mean() + ((Xn - mu) / sd) @ w


def loo(X, y, cols=None):
    cols = list(range(X.shape[1])) if cols is None else cols
    pred, base, res = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
    for j in range(len(y)):
        m = np.arange(len(y)) != j
        f = ridge_fit(X[m][:, cols], y[m])
        pred[j] = f(X[j:j + 1, cols])[0]
        base[j] = y[m].mean()
    res = np.abs(y - pred)
    r2 = 1 - ((y - pred) ** 2).sum() / ((y - base) ** 2).sum()
    rs = lambda a: np.argsort(np.argsort(a))
    return {"r2": float(r2), "spearman": float(np.corrcoef(rs(pred), rs(y))[0, 1]), "pred": pred, "res": res}


def jackknife_plus(X, y):
    n = len(y)
    lo, hi = [], []
    fits, R = [], np.zeros(n)
    for j in range(n):
        m = np.arange(n) != j
        f = ridge_fit(X[m], y[m])
        fits.append(f)
        R[j] = abs(y[j] - f(X[j:j + 1])[0])
    cover = []
    for t in range(n):                          # coverage of test class t by the jackknife+ interval of the rest
        idx = [j for j in range(n) if j != t]
        mus = np.array([fits[j](X[t:t + 1])[0] for j in idx])        # fit without j (contains t: slight optimism)
        k = int(np.ceil((1 - ALPHA) * (len(idx) + 1)))
        if k > len(idx):
            cover.append(True)
            continue
        lo_t = np.sort(mus - R[idx])[len(idx) - k]
        hi_t = np.sort(mus + R[idx])[k - 1]
        cover.append(lo_t <= y[t] <= hi_t)
        lo.append(lo_t)
        hi.append(hi_t)
    return float(np.mean(cover)), float(np.median(np.array(hi) - np.array(lo))) if hi else None


def curve():
    out = []
    for d in sorted(glob.glob(os.path.join(FINAL, "*_generated"))):
        cls = os.path.basename(d)
        t = {n: target(cls, "deeponet", n) for n in (100, 250, 1000)}
        if None in t.values():
            continue
        b = (t[250] - t[100]) / (np.log10(250) - np.log10(100))
        pred = t[250] + b * (np.log10(1000) - np.log10(250))
        out.append(abs(pred - t[1000]) <= np.log10(1.5))
    return float(np.mean(out)) if out else None, len(out)


def score(interim=False, log=print):
    res = {}
    for arch in ("deeponet", "transolver_film"):
        for n in (100, 1000):
            X, y, names = dataset(arch, n)
            if len(y) < 10:
                res[f"{arch}_n{n}"] = {"n_classes": len(y)}
                continue
            L = loo(X, y)
            one = loo(X, y, [FEATURES.index("fem2_L2")])
            cov, width = jackknife_plus(X, y)
            f = ridge_fit(X, y)
            res[f"{arch}_n{n}"] = {"n_classes": len(y), "loo_r2": L["r2"], "loo_spearman": L["spearman"],
                                   "loo_r2_fem2_only": one["r2"], "jackknife_plus_coverage": cov,
                                   "jackknife_plus_median_width_decades": width,
                                   "loo_abs_error_median_decades": float(np.median(L["res"]))}
    cv, ncv = curve()
    res["curve_within_1.5"], res["curve_n_classes"] = cv, ncv
    n_d = res.get("deeponet_n1000", {}).get("n_classes", 0)
    pre = json.load(open(os.path.join(HERE, "ap_preregistration.json")))
    H = pre["hypotheses"]
    if interim or n_d < MIN_CLASSES:
        hyp = {k: H[k] | {"verdict": "INCONCLUSIVE", "prediction_confirmed": None} for k in H}
        note = f"interim: {n_d} DeepONet classes (< {MIN_CLASSES}); no verdicts"
    else:
        d, t = res["deeponet_n1000"], res["transolver_film_n1000"]
        v = {"AP1": d["loo_r2"] >= 0.5, "AP2": t.get("loo_spearman", 0) >= 0.7,
             "AP3": d["jackknife_plus_coverage"] >= 0.85, "AP4": (cv or 0) >= 0.7,
             "AP5": d["loo_r2"] >= d["loo_r2_fem2_only"] + 0.05}
        hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                          "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
        note = "final"
    out = {"preregistration_frozen": pre["frozen_utc"], "note": note, "results": res, "hypotheses": hyp}
    name = "ap_score_interim.json" if note != "final" else "ap_score.json"
    json.dump(out, open(os.path.join(HERE, name), "w"), indent=1)
    log(f"AP ({note}): " + json.dumps({k: (round(v["loo_r2"], 3) if isinstance(v, dict) and "loo_r2" in v else v)
                                     for k, v in res.items()}))
    return out


if __name__ == "__main__":
    if not sys.argv[1:] or sys.argv[1] != "score":
        raise SystemExit("usage: python -m omar_pfem.verification_agent.round_ap score [--interim]")
    score("--interim" in sys.argv)
