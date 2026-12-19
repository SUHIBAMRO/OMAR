"""CRASHTRAL-style statistics for round Z (exploratory, NOT pre-registered; 18 Dec 2026).

Professor Rabczuk's reply of 5 Dec asks for a comparison "similar to our first paper and what has been done in
CRASHTRAL" (arXiv 2612.04257). Its evaluation adds, beyond mean errors (notes:
verification_workflow/references/crashtral_evaluation_notes.md):
  (1) 95% bootstrap intervals over test cases, and whether the best and second-best model are separated;
  (2) paired per-case comparison of all models (a game per test case, lower error wins, draw within 1%),
      summarised by a Bradley-Terry fit on the Elo scale;
  (3) the error over the most severe third of the test cases (here: largest reference peak displacement);
  (4) learning curves fitted by E + A N^-alpha and the number of training samples needed for a target error
      (data-efficiency multiplier);
  (5) accuracy against cost (training seconds, parameters, inference time) and the Pareto front;
  (6) shape fidelity: share of quadrature points with a non-positive Jacobian (inverted elements) and share
      of test cases whose strain energy is not finite.

Input: the per-test-sample QoIs in no_zoo_runs/final/<class>/<arch>_l2_seed<s>.json (qoi_rows) and the
learning curves in no_zoo_runs/curve/*.json. Output: no_zoo_crashtral.json and a printed summary.

    python -m omar_pfem.verification_agent.no_zoo_crashtral [runs_dir]
"""
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
           "G_nh_stepped_plate", "H_nh_beam_hole")
KEYS = ("rel_L2", "rel_H1", "energy", "reaction", "reaction_moment", "stress_L2", "local_u", "local_vm", "peak_vm")
GAME_KEYS = ("rel_L2", "rel_H1", "stress_L2", "local_vm")
RNG_SEED, N_BOOT, DRAW = 20261218, 2000, 0.01


def load_runs(runs, archs=None):
    """{cls: {arch: {"rows": {i: {key: seed-averaged value}}, "train_s", "n_param", "inf_ms"}}} for loss l2,
    reference-level training data, both seeds (a class/arch with a missing or diverged seed is left out)."""
    out = {}
    for cls in CLASSES:
        for f0 in sorted(glob.glob(os.path.join(runs, "final", cls, "*_l2_seed0.json"))):
            arch = os.path.basename(f0)[:-len("_l2_seed0.json")]
            if archs is not None and arch not in archs:
                continue
            R = [json.load(open(f)) for f in (f0, f0.replace("_seed0", "_seed1")) if os.path.exists(f)]
            if len(R) < 2 or any(r.get("diverged") or "qoi_rows" not in r for r in R):
                continue
            rows = {}
            for i in sorted({q["i"] for q in R[0]["qoi_rows"]} & {q["i"] for q in R[1]["qoi_rows"]}):
                q0 = next(q for q in R[0]["qoi_rows"] if q["i"] == i)
                q1 = next(q for q in R[1]["qoi_rows"] if q["i"] == i)
                rows[i] = {k: float(np.mean([q0.get(k, np.nan), q1.get(k, np.nan)])) for k in KEYS}
                rows[i]["inverted"] = float(np.mean([q0.get("nonfinite_stress_fraction", np.nan),
                                                     q1.get("nonfinite_stress_fraction", np.nan)]))
            out.setdefault(cls, {})[arch] = {
                "rows": rows, "train_s": float(np.mean([r["train_seconds"] for r in R])),
                "n_param": int(R[0]["n_param"]),
                "inf_ms": 1e3 * float(np.mean([r.get("inference_seconds_mean", np.nan) for r in R]))}
    return out


def severity(cls):
    """Reference peak displacement of every test sample (the 'severity' of the case)."""
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    n = len(Z["params"])
    return {i: float(np.abs(Z[f"u_{i}"]).max()) for i in range(n)}


def boot_ci(v, rng):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return [float("nan")] * 3
    b = rng.choice(v, (N_BOOT, len(v))).mean(1)
    return [float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def bradley_terry(archs, games, iters=500):
    """games: list of (a, b, score_a) with score 1, 0.5 or 0. MM algorithm (Hunter 2004); Elo = 400 log10(p),
    centred at 1000. Draws count as half a win for each side."""
    A = {a: k for k, a in enumerate(archs)}
    n = len(archs)
    W = np.zeros(n)
    N = np.zeros((n, n))
    for a, b, s in games:
        W[A[a]] += s
        W[A[b]] += 1 - s
        N[A[a], A[b]] += 1
        N[A[b], A[a]] += 1
    for i in range(n):                                   # one virtual draw per pair: keeps the fit finite when
        for j in range(i + 1, n):                        # a model wins every game (few test cases)
            W[i] += 0.5
            W[j] += 0.5
            N[i, j] += 1
            N[j, i] += 1
    p = np.ones(n)
    for _ in range(iters):
        den = np.array([sum(N[i, j] / (p[i] + p[j]) for j in range(n) if j != i) for i in range(n)])
        p = np.where(den > 0, np.maximum(W, 1e-3) / np.maximum(den, 1e-12), p)
        p /= np.exp(np.mean(np.log(p)))
    elo = 400 * np.log10(p)
    return {a: float(1000 + elo[A[a]] - elo.mean()) for a in archs}


def learning_curves(runs, compact=None):
    """From no_zoo_runs/curve/*.json, or from the 'C' lines of a compact output when those files are absent."""
    curves = {}
    if compact and not glob.glob(os.path.join(runs, "curve", "*.json")):
        from omar_pfem.verification_agent.no_zoo_score import parse
        for (a, n, seed), v in parse(compact)[3].items():
            if seed == 0 and np.isfinite(v["L2"]):
                curves.setdefault(a, {})[int(n)] = float(v["L2"])
    for f in glob.glob(os.path.join(runs, "curve", "*.json")):
        r = json.load(open(f))
        if r.get("diverged"):
            continue
        L2 = r.get("mean_rel_L2")
        if L2 is not None and r.get("seed", 0) == 0:
            curves.setdefault(r["arch"], {})[int(r["n_train"])] = float(L2)
    out = {}
    try:
        from scipy.optimize import curve_fit
    except ImportError:                                  # pragma: no cover
        curve_fit = None
    for a, c in curves.items():
        n = np.array(sorted(c), float)
        e = np.array([c[int(k)] for k in n])
        if len(n) < 3:
            continue
        sl, lc = np.polyfit(np.log(n), np.log(e), 1)
        fit = {"points": {int(k): float(v) for k, v in zip(n, e)}, "power_law": {"A": float(math.exp(lc)),
                                                                                "alpha": float(-sl)}}
        if curve_fit is not None and len(n) >= 4:
            try:
                (E, Ac, al), _ = curve_fit(lambda x, E, A, al: E + A * x ** (-al), n, e,
                                           p0=[e.min() / 2, e.max() * n.min() ** 0.5, 0.5],
                                           bounds=([0, 0, 0.01], [e.min(), np.inf, 3]), maxfev=20000)
                fit["E_A_alpha"] = {"E": float(E), "A": float(Ac), "alpha": float(al),
                                    "note": "4 points, 3 parameters: indicative only"}
            except Exception as ex:                      # noqa: BLE001
                fit["E_A_alpha"] = {"failed": str(ex)[:80]}
        out[a] = fit
    # samples needed for a target error (power law, extrapolated beyond 400 marked)
    if out:
        best400 = min(f["points"].get(400, np.inf) for f in out.values())
        for t_rel in (1.0, 1.25, 1.5):
            t = best400 * t_rel
            for a, f in out.items():
                A, al = f["power_law"]["A"], f["power_law"]["alpha"]
                need = (A / t) ** (1 / al) if al > 0 else float("inf")
                f.setdefault("samples_for_target", {})[f"{t_rel:g}x_best400"] = {
                    "target": float(t), "samples": float(need), "extrapolated": bool(need > 400 or need < 50)}
    return out


def pareto(points):
    """points: {arch: (cost, error)} -> archs on the Pareto front (no other arch cheaper AND more accurate)."""
    return sorted(a for a, (c, e) in points.items()
                  if not any((c2 <= c and e2 < e) or (c2 < c and e2 <= e) for b, (c2, e2) in points.items() if b != a))


ROUND_Z = ("deeponet", "deeponet_ff", "transolver", "transolver_film", "lno", "gnot", "mgn")


def analyse(runs=os.path.join(HERE, "no_zoo_runs"), archs=None, out_name="no_zoo_crashtral.json", compact=None):
    """archs: restrict to these architectures (default: all with both seeds on a class)."""
    rng = np.random.default_rng(RNG_SEED)
    D = load_runs(runs, archs)
    out = {"note": "exploratory, not pre-registered (CRASHTRAL-style statistics)", "classes": {}, "elo": {},
           "learning_curves": learning_curves(runs, compact)}
    all_games = {k: [] for k in GAME_KEYS}
    for cls, A in D.items():
        archs = sorted(A)
        sev = severity(cls)
        common = sorted(set.intersection(*[set(A[a]["rows"]) for a in archs]))
        top = sorted(common, key=lambda i: sev.get(i, 0))[-max(1, len(common) // 3):]
        C = {"n_test": len(common), "archs": archs, "ci": {}, "separation": {}, "severe_third": {}, "games": {},
             "pareto_train_s_vs_L2": None, "cost": {}, "shape": {}}
        for k in KEYS:
            C["ci"][k] = {a: boot_ci([A[a]["rows"][i][k] for i in common], rng) for a in archs}
            fin = {a: v for a, v in C["ci"][k].items() if np.isfinite(v[0])}
            if len(fin) >= 2:
                b1, b2 = sorted(fin, key=lambda a: fin[a][0])[:2]
                d = np.array([A[b1]["rows"][i][k] - A[b2]["rows"][i][k] for i in common])
                d = d[np.isfinite(d)]
                bd = rng.choice(d, (N_BOOT, len(d))).mean(1) if len(d) > 1 else np.array([np.nan])
                C["separation"][k] = {"best": b1, "second": b2, "diff_ci": [float(np.percentile(bd, 2.5)),
                                                                            float(np.percentile(bd, 97.5))],
                                      "separated": bool(np.percentile(bd, 97.5) < 0)}
            C["severe_third"][k] = {a: float(np.nanmean([A[a]["rows"][i][k] for i in top])) for a in archs}
        for k in GAME_KEYS:
            games = []
            for x in range(len(archs)):
                for y in range(x + 1, len(archs)):
                    a, b = archs[x], archs[y]
                    for i in common:
                        ea, eb = A[a]["rows"][i][k], A[b]["rows"][i][k]
                        if not (np.isfinite(ea) and np.isfinite(eb)):
                            continue
                        s = 0.5 if abs(ea - eb) <= DRAW * max(ea, eb) else float(ea < eb)
                        games.append((a, b, s))
            all_games[k] += games
            wins = {a: float(np.mean([s if g[0] == a else 1 - s for g in games for s in [g[2]] if a in g[:2]]))
                    for a in archs}
            C["games"][k] = {"win_rate": wins, "n_games": len(games)}
        pts = {a: (A[a]["train_s"], C["ci"]["rel_L2"][a][0]) for a in archs}
        C["pareto_train_s_vs_L2"] = pareto(pts)
        C["cost"] = {a: {"train_s": A[a]["train_s"], "n_param": A[a]["n_param"], "inf_ms": A[a]["inf_ms"]}
                     for a in archs}
        C["shape"] = {a: {"inverted_qp_share": float(np.nanmean([A[a]["rows"][i]["inverted"] for i in common])),
                          "energy_nonfinite_cases": float(np.mean([not np.isfinite(A[a]["rows"][i]["energy"])
                                                                   for i in common]))} for a in archs}
        out["classes"][cls] = C
    archs_all = sorted({a for A in D.values() for a in A})
    for k, g in all_games.items():
        if g:
            out["elo"][k] = bradley_terry(archs_all, g)
    json.dump(out, open(os.path.join(HERE, out_name), "w"), indent=1, default=float)
    for k, e in out["elo"].items():
        print(k, "Elo:", ", ".join(f"{a} {v:.0f}" for a, v in sorted(e.items(), key=lambda kv: -kv[1])))
    for cls, C in out["classes"].items():
        s = C["separation"].get("rel_L2", {})
        print(cls, "best L2", s.get("best"), "vs", s.get("second"), "separated" if s.get("separated") else "not separated",
              "| Pareto (train s vs L2):", C["pareto_train_s_vs_L2"])
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    if sys.argv[1:] == ["roundZ"]:
        analyse(archs=ROUND_Z, out_name="no_zoo_crashtral_roundZ.json",
                compact=os.path.join(HERE, "cluster_jobs", "no_zoo_compact_2026-12-19.txt"))
    else:
        analyse(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "no_zoo_runs"))
