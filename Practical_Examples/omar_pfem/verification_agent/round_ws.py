"""Round WS (pre-registered in ws_preregistration.json): an exact finite-element solution started from the
neural-operator prediction ("warm start") against the same solver started from zero ("cold start").

Omar, 25 Dec: the repair (round AR) is exact only on the patch; he asked for a result that is right at every
point. Every point right = the discrete finite-element equilibrium. The operator can still pay off if it makes that
solve cheaper: Newton's method started from the (repaired, admissible) prediction at the full load instead of load
steps from the undeformed state.

Per test sample (the first N_SAMPLES of each class's test set) on its stored reference mesh (round_phys.discretisations:
fem_fast.Discretisation built from the stored nodes and elements, identity checked):
  cold   Newton from u = 0 with 1 load step, falling back to 2, 4, ..., 64 steps (the policy of fem_fast); full
         Newton steps, halved only where a step inverts an element; ||R|| <= 1e-10 ||R_0|| per load step, 30 iterations
  warm   per architecture (DeepONet, Transolver-FiLM; stored final predictions, seed 0, H1 loss): supported DOFs set
         to zero (the prediction is not exactly zero there), repair (admissible_repair.repair) and the same Newton iteration at the full load from the repaired prediction,
         converged when ||R|| <= 1e-10 ||f_ext|| (the cold start's criterion relative to its first residual, which at
         t = 1/n from zero is close to ||f_ext|| / n); not converged in 30 iterations -> falls back to the cold path
         (recorded as a failure of the warm start). Its time includes the repair.
  checks the stored label is an equilibrium (||R(u_ref)|| <= 1e-6 ||f_ext||); cold and stored label agree.
Same machine, same linear solver (SciPy sparse LU) for both; times are wall seconds of one Python process.

    python -m omar_pfem.verification_agent.round_ws run --src <dir with no_zoo_runs/final>
    python -m omar_pfem.verification_agent.round_ws score
"""
import argparse
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ws_runs")
N_SAMPLES = 5
ARCHS = ("deeponet", "transolver_film")
TOL, MAX_IT = 1e-10, 30
STEPS = (1, 2, 4, 8, 16, 32, 64)
KEY = {"class_A": "A_nh_plate_hole"}


def newton(D, u0, scale, ref_norm=None, tol=TOL, max_it=MAX_IT):
    """Full Newton steps (halved only if the step inverts an element). Returns (u, iterations, converged).
    ref_norm None: relative to the first residual (cold start); else relative to ref_norm (warm start)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    import torch
    u = u0.clone()
    r0 = None
    for it in range(max_it + 1):
        R = D.residual(u, scale)
        nr = float(R.norm())
        if not np.isfinite(nr):
            return u, it, False
        r0 = nr if r0 is None else r0
        if nr <= tol * (ref_norm if ref_norm is not None else r0) and (it > 0 or ref_norm is not None):
            return u, it, True
        if it == max_it:
            return u, it, False
        K = sp.coo_matrix((D.tangent_values(u).numpy(), (D.row.numpy(), D.col.numpy())), shape=(D.m, D.m)).tocsc()
        du = torch.tensor(spla.spsolve(K, -R.numpy()))
        a = 1.0
        for _ in range(30):
            if np.isfinite(float(D.residual(u + a * du, scale).norm())):
                break
            a *= 0.5
        u = u + a * du
    return u, max_it, False


def cold(D):
    import torch
    t = time.perf_counter()
    its = 0
    for ns in STEPS:
        u = torch.zeros(D.m, dtype=torch.float64)
        ok = True
        for s in range(1, ns + 1):
            u, it, conv = newton(D, u, s / ns)
            its += it
            if not conv:
                ok = False
                break
        if ok:
            return u, {"seconds": time.perf_counter() - t, "iterations": its, "load_steps": ns, "converged": True}
    return None, {"seconds": time.perf_counter() - t, "iterations": its, "load_steps": None, "converged": False}


def warm(D, u_nodal, prob, nodes, elems):
    import torch
    from omar_pfem.verification_agent import admissible_repair as AR
    t = time.perf_counter()
    # the solver holds the supported DOFs at zero; the prediction is not exactly zero there, and the tiny corner
    # elements next to a support invert when those values are set to zero -> set them first, then repair
    ub = u_nodal.astype(np.float64).reshape(-1).copy()
    fixed = np.ones(ub.size, bool)
    fixed[D.free] = False
    ub[fixed] = 0.0
    ur, info = AR.repair(nodes, elems, ub.reshape(-1, 2), prob, harmonic=True)
    t_rep = time.perf_counter() - t
    u0 = torch.tensor(ur.reshape(-1), dtype=torch.float64)[D.free_t]
    fn = float(D.fext.norm())
    u, it, conv = newton(D, u0, 1.0, ref_norm=fn)
    rec = {"repair_seconds": t_rep, "repaired": info["repaired"], "repair_success": info["success"],
           "inverted_elements_after_bc": info["n_inverted_elements"],
           "iterations": it, "converged": conv}
    if not conv:                                          # fall back to the cold path (counted as a failure)
        u, c = cold(D)
        rec["fallback_iterations"] = c["iterations"]
    rec["seconds"] = time.perf_counter() - t
    return u, rec


def run_class(cls, src, log=print):
    import torch
    from omar_pfem.verification_agent import round_phys as PH
    from omar_pfem.verification_agent.no_qoi import StoredRef
    path = os.path.join(OUT, f"{cls}.json")
    if os.path.exists(path):
        return json.load(open(path))
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    P = {a: np.load(os.path.join(src, "no_zoo_runs", "final", cls, f"{a}_l2h1_seed0_pred.npz")) for a in ARCHS}
    rows = []
    for i in range(min(N_SAMPLES, len(Z["params"]))):
        samp = {"p": Z["params"][i], "x": Z[f"nodes_{i}"], "e": Z[f"elements_{i}"]}
        PH_cls = KEY.get(cls, cls)
        D = PH.discretisations(PH_cls, [samp], "cpu")[0] if PH_cls == cls else _disc_A(cls, samp)
        R = StoredRef(cls, "test", i, Z)
        uref = torch.tensor(Z[f"u_{i}"].reshape(-1), dtype=torch.float64)[D.free_t]
        fn = float(D.fext.norm())
        lab = float(D.residual(uref, 1.0).norm()) / fn
        if lab > 1e-6:
            raise RuntimeError(f"{cls} sample {i}: stored label residual {lab:.2e} (not an equilibrium of this discretisation)")
        uc, c = cold(D)
        row = {"i": i, "dofs": int(D.m), "label_residual": lab, "cold": c}
        if uc is not None:
            row["cold"]["diff_to_label"] = float((uc - uref).norm() / uref.norm())
        row["warm"] = {}
        for a in ARCHS:
            uw, w = warm(D, P[a][f"pred_{i}"], R.prob, R.nodes, R.elems)
            if uw is not None and uc is not None:
                w["diff_to_cold"] = float((uw - uc).norm() / uc.norm())
            w["start_error"] = float((torch.tensor(P[a][f"pred_{i}"].reshape(-1), dtype=torch.float64)[D.free_t] - uref).norm() / uref.norm())
            row["warm"][a] = w
        rows.append(row)
        log(f"WS {cls} {i}: dofs {D.m}, cold {c['iterations']} it / {c['load_steps']} steps {c['seconds']:.1f} s; "
            + "; ".join(f"{a} {w['iterations']} it {w['seconds']:.1f} s{'' if w['converged'] else ' (FAILED)'}" for a, w in row["warm"].items()))
    d = {"class": cls, "host": os.uname()[1], "rows": rows}
    os.makedirs(OUT, exist_ok=True)
    json.dump(d, open(path, "w"), indent=0)
    return d


def _disc_A(cls, samp):
    """class_A: the dataset description lives under A_nh_plate_hole (no_qoi.KEY)."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import fem_fast as FF
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    ref = json.load(open(os.path.join(HERE, "no_runs", cls, "pilot.json"))).get("reference", {})   # class A: older pilot format
    prob = G2.make(P.CLASSES[KEY[cls]]["description"](samp["p"]))
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    L = GA.level_from_nodes(prob, samp["x"], samp["e"], straight=straight and ref.get("mesh") == "graded")
    if L["nodes"].shape != samp["x"].shape or not np.array_equal(L["elements"], samp["e"]):
        raise RuntimeError(f"{cls}: mesh from the stored nodes differs")
    return FF.Discretisation(prob, L, "cpu")


def run(src, log=print):
    pre = json.load(open(os.path.join(HERE, "ws_preregistration.json")))
    log(f"preregistration frozen {pre['frozen_utc']}")
    classes = sorted({f.split(os.sep)[-2] for f in glob.glob(os.path.join(src, "no_zoo_runs", "final", "*", "*_l2h1_seed0_pred.npz"))})
    if len(classes) != 32:
        raise SystemExit(f"STOP: {len(classes)} classes with predictions, expected 32")
    for cls in classes:
        run_class(cls, src, log)


def score(log=print):
    pre = json.load(open(os.path.join(HERE, "ws_preregistration.json")))
    H = pre["hypotheses_and_predictions"]
    D = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "*.json")))]
    rows = [(d["class"], r) for d in D for r in d["rows"] if r["cold"]["converged"]]
    W = [(c, a, r, r["warm"][a]) for c, r in rows for a in ARCHS]
    out = {"preregistration_frozen": pre["frozen_utc"], "n_classes": len(D), "n_samples": len(rows), "hypotheses": {}}
    res = {}
    res["WS1_full_load"] = [w["converged"] for c, a, r, w in W]
    both = [w for c, a, r, w in W if w["converged"]]
    res["WS2_same_solution"] = [w.get("diff_to_cold", 1) <= 1e-8 for w in both]
    res["WS3_fewer_iterations"] = [w["iterations"] < r["cold"]["iterations"] for c, a, r, w in W if w["converged"]]
    sp = np.array([r["cold"]["seconds"] / w["seconds"] for c, a, r, w in W])
    out["speedup_median"] = float(np.median(sp)) if len(sp) else None
    out["speedup_by_arch"] = {a: float(np.median([r["cold"]["seconds"] / w["seconds"] for c, aa, r, w in W if aa == a])) for a in ARCHS}
    res["WS4_speedup_1p5"] = [out["speedup_median"] is not None and out["speedup_median"] >= 1.5]
    res["WS5_speedup_3"] = [out["speedup_median"] is not None and out["speedup_median"] >= 3]
    film_better = []
    for d in D:
        f = [r["warm"]["transolver_film"]["iterations"] for r in d["rows"] if r["cold"]["converged"]]
        g = [r["warm"]["deeponet"]["iterations"] for r in d["rows"] if r["cold"]["converged"]]
        if f and g:
            film_better.append(np.mean(f) < np.mean(g))
    res["WS6_film_fewer"] = film_better
    thr = {"WS1_full_load": 0.9, "WS2_same_solution": 0.95, "WS3_fewer_iterations": 2 / 3, "WS4_speedup_1p5": 1,
           "WS5_speedup_3": 1, "WS6_film_fewer": 2 / 3}
    for k, v in res.items():
        n, s = len(v), int(sum(v))
        mn = 1 if k in ("WS4_speedup_1p5", "WS5_speedup_3") else (20 if k == "WS6_film_fewer" else pre["min_samples"])
        if k in ("WS4_speedup_1p5", "WS5_speedup_3") and len(rows) < pre["min_samples"]:
            mn = 10 ** 9
        verdict = "INCONCLUSIVE" if n < mn else ("TRUE" if s >= thr[k] * n else "FALSE")
        out["hypotheses"][k] = {"count": f"{s}/{n}", "threshold": thr[k], "verdict": verdict, "prediction": H[k]["prediction"],
                                "prediction_confirmed": None if verdict == "INCONCLUSIVE" else (verdict == "TRUE") == H[k]["prediction"]}
        log(k, out["hypotheses"][k])
    log("speed-up median", out["speedup_median"], out["speedup_by_arch"])
    json.dump(out, open(os.path.join(HERE, "ws_score.json"), "w"), indent=1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score", "dev"))
    ap.add_argument("--src")
    ap.add_argument("--cls", default="B_nh_cook")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.src)
    elif a.cmd == "score":
        score()
    else:                                                    # development: one class, results not stored
        global OUT, N_SAMPLES
        OUT, N_SAMPLES = os.environ["WS_DEV_DIR"], 1
        import shutil
        shutil.rmtree(OUT, ignore_errors=True)
        run_class(a.cls, a.src)


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
