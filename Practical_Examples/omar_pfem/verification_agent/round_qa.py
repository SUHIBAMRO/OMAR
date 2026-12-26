"""Round QA (26 Dec 2026): audit of the coarse-FEM evaluation no_qoi.evaluate_fem against the exact evaluation of
qoi_exact.py (pre-registration: qa_preregistration.json).

For each unit (class, test sample) the reference fields are built as in the stored data, every coarse level
(2, 3, 4, 6, 8) is solved exactly as in no_qoi.fem, and the coarse solution is evaluated twice at the reference
quadrature points: with the central-difference gradients of no_qoi.evaluate_fem ("old"; computed here with the
same formula and checked bitwise against no_qoi.evaluate_fem at the first level of every unit) and with the exact
P2 gradients of qoi_exact ("exact"). The old values are also compared with the stored ones (qoi_fem_coarse.json).

Sets:
  handmade  classes B-H (stored test.npz, 25 test samples each): reference = stored mesh and solution
            (no_qoi.reference, mesh identity checked).
  nb        40 classes drawn with seed 28 from the 4,082 classes verified in round NB, test sample 0: reference
            re-solved with dataset_platform.solve at the stored reference level and mesh (the data job's code path;
            the stored test.npz of these classes is on the cluster only).

    python -m omar_pfem.verification_agent.round_qa run --set handmade|nb [--workers 3]
    python -m omar_pfem.verification_agent.round_qa score
Output: qa_runs/<class>__<i>.json (resumable), qa_score.json.
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "qa_runs")
LEVELS = (2, 3, 4, 6, 8)
HANDMADE = ("B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
            "G_nh_stepped_plate", "H_nh_beam_hole")
N_NB, SEED = 40, 28
MEASURES = ("rel_L2", "rel_H1", "energy", "stress_L2", "local_u", "local_vm", "peak_vm", "local_vm_all", "peak_vm_all")


def nb_classes():
    d = json.load(open(os.path.join(HERE, "knowledge_experiment_nb.json")))
    pool = sorted({r["class"] for r in d["rows"]})
    if len(pool) != 4082:
        raise SystemExit(f"STOP: {len(pool)} verified NB classes, expected 4082")
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(pool, N_NB, replace=False).tolist())


def units(which):
    if which == "handmade":
        return [(c, i) for c in HANDMADE for i in range(25)]
    if which == "nb":
        return [(c, 0) for c in nb_classes()]
    raise SystemExit(f"unknown set {which}")


def _fd_grad(b, Uc, X, d):
    from omar_pfem.verification_agent import kinn as K
    G = np.zeros((2, 2, X.shape[0]))
    for j in range(2):
        e = np.zeros(2)
        e[j] = d
        G[:, j] = (K._probe_vec(b, Uc, X + e) - K._probe_vec(b, Uc, X - e)).T / (2 * d)
    return G


def unit(args):
    """One (class, test sample): old and exact evaluation of every coarse level (spawned worker)."""
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import class_generator  # noqa: F401
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent import kinn as K
    from omar_pfem.verification_agent import no_qoi as Q
    from omar_pfem.verification_agent import qoi_exact as E
    cls, i, which = args
    t0 = time.time()
    rec = {"class": cls, "i": i, "set": which}
    if which == "handmade":
        prob, lev, U, p = Q.reference(cls, "test", i)
        mesh = str(np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))["mesh"])
    else:
        man = json.load(open(os.path.join(HERE, "no_runs", cls, "manifest.json")))
        mesh, n_ref = man["reference"]["mesh"], int(man["reference"]["level"])
        p = P.sample(cls, man["n_test"], 1)[i]
        s = P.solve(cls, p, n_ref, mesh)
        lev, U = s["level"], s["u"]
        from omar_pfem.verification_agent import geometry2d as G2
        prob = G2.make(P.CLASSES[cls]["description"](p))
        rec["fingerprint_matches_data_job"] = P.fingerprint() == man.get("fingerprint")
        rec["reference_load_steps"] = s["load_steps"]
    rec["mesh"] = mesh
    ref = Q.RefFields(prob, lev, U)
    X = ref.X.reshape(2, -1).T
    shp = ref.X.shape[1:]
    corners = [(c["x"] * prob.a, c["y"] * prob.a) for c in prob.corners if min(c["rate_limiting"]) < 1.0]
    stored = {r["n"]: r for r in json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
              if r["i"] == i}
    rec["levels"] = []
    for n in LEVELS:
        straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
        lc = GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None, straight=straight and mesh == "graded")
        uc = None
        for steps in P.STEPS:
            try:
                uc, _ = GA.solve_skfem_pardiso(prob, lc, nsteps=steps)
                if np.all(np.isfinite(uc)):
                    break
            except Exception:                                 # noqa: PERF203
                uc = None
        row = {"n": n, "n_dof": int(lc["n_dof"])}
        if uc is None or not np.all(np.isfinite(uc)):
            row["failed"] = True
            rec["levels"].append(row)
            continue
        b = lc["bv"]
        d = Q.DELTA * prob.a
        val = K._probe_vec(b, uc, X).T
        Gfd = _fd_grad(b, uc, X, d)
        Ucf = b.interpolate(uc)
        W, RM, pts = Q.energy(prob, Ucf.grad, b.dx), Q.reaction(prob, lc, uc), prob.point_values(uc, b, lc["msh"])
        old = Q.compare(ref, val.reshape((2,) + shp), Gfd.reshape((2, 2) + shp), W, RM, pts)
        if n == LEVELS[0]:                                     # same formula as no_qoi.evaluate_fem, bitwise
            chk = Q.evaluate_fem(ref, prob, lc, uc)
            same = all((chk[k] == old[k]) or (np.isnan(chk[k]) and np.isnan(old[k])) for k in chk)
            if not same:
                raise RuntimeError(f"{cls} {i}: the old evaluation here differs from no_qoi.evaluate_fem")
            rec["old_formula_checked"] = True
        vx, Gx, loc = E.Locator(b).evaluate(uc, X)
        exact = Q.compare(ref, vx.reshape((2,) + shp), Gx.reshape((2, 2) + shp), W, RM, pts)
        gd = np.abs(Gfd - Gx).max(axis=(0, 1))
        off = np.where(gd > 1e-3)[0]
        dc = (np.min([np.hypot(X[off, 0] - cx, X[off, 1] - cy) for cx, cy in corners], 0) / prob.a
              if (len(off) and corners) else np.full(len(off), np.nan))
        worst = off[np.argsort(gd[off])[::-1][:50]] if len(off) else off
        row.update({"old": {k: old[k] for k in MEASURES}, "exact": {k: exact[k] for k in MEASURES},
                    "old_nonfinite": old["nonfinite_stress_fraction"], "exact_nonfinite": exact["nonfinite_stress_fraction"],
                    "values_max_diff": float(np.abs(vx - val).max() / np.abs(val).max()),
                    "outside_fraction": float(np.mean(loc["outside"] > E.TOL)),
                    "n_points": int(len(gd)), "n_fd_off": int(len(off)), "fd_off_max": float(gd.max()),
                    "fd_off_corner_dist_max": float(np.nanmax(dc)) if len(off) and corners else None,
                    "fd_off_corner_dist_median": float(np.nanmedian(dc)) if len(off) and corners else None,
                    "worst_points": X[worst].round(7).tolist(), "worst_diff": gd[worst].round(5).tolist()})
        if n in stored and "failed" not in stored[n]:
            row["stored_old"] = {k: stored[n].get(k) for k in ("rel_L2", "rel_H1", "stress_L2")}
            row["stored_match"] = all(stored[n].get(k) is not None and abs(old[k] - stored[n][k]) <= 1e-6 * abs(stored[n][k])
                                      for k in ("rel_L2", "rel_H1", "stress_L2"))
        rec["levels"].append(row)
    rec["corners"] = [[round(x, 6), round(y, 6)] for x, y in corners]
    rec["a"] = float(prob.a)
    rec["seconds"] = time.time() - t0
    return rec


def run(which, workers=3, log=print):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(OUT, exist_ok=True)
    todo = [(c, i) for c, i in units(which) if not os.path.exists(os.path.join(OUT, f"{c}__{i}.json"))]
    log(f"set {which}: {len(units(which))} units, {len(todo)} to do")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        futs = {ex.submit(unit, (c, i, which)): (c, i) for c, i in todo}
        for f in as_completed(futs):
            c, i = futs[f]
            try:
                rec = f.result()
            except Exception as e:                            # noqa: BLE001
                rec = {"class": c, "i": i, "set": which, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            path = os.path.join(OUT, f"{c}__{i}.json")
            json.dump(rec, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
            L8 = next((r for r in rec.get("levels", []) if r["n"] == 8 and "old" in r), None)
            log(f"{c} {i}: " + (rec.get("error") or f"stress_L2 at 8 old {L8['old']['stress_L2']:.4f} exact "
                                f"{L8['exact']['stress_L2']:.4f}; rel_H1 {L8['old']['rel_H1']:.2e} -> "
                                f"{L8['exact']['rel_H1']:.2e}; {rec['seconds']:.0f} s" if L8 else "no level 8"))
    log("DONE")


def load(which):
    out = []
    for c, i in units(which):
        f = os.path.join(OUT, f"{c}__{i}.json")
        if os.path.exists(f):
            out.append(json.load(open(f)))
    return out


def score():
    pre = json.load(open(os.path.join(HERE, "qa_preregistration.json")))
    H_, N_ = load("handmade"), load("nb")
    complete = len(H_) == len(units("handmade")) and len(N_) == len(units("nb"))
    rows = [(u, r) for u in H_ + N_ if "levels" in u for r in u["levels"] if "old" in r]
    nb_ok = [u for u in N_ if "levels" in u and all(r.get("stored_match") for r in u["levels"] if "old" in r)]
    hm_chk = [r.get("stored_match") for u in H_ if "levels" in u and u["i"] in (0, 1) for r in u["levels"] if "old" in r]

    def rel(a, b):
        return abs(a - b) / abs(b) if b else (0.0 if a == b else np.inf)
    same_keys = ("rel_L2", "energy", "local_u", "local_vm", "peak_vm")
    qa2 = np.mean([all(rel(r["exact"][k], r["old"][k]) <= 1e-6 for k in same_keys) for _, r in rows]) if rows else None
    qa3 = np.mean([rel(r["exact"]["rel_H1"], r["old"]["rel_H1"]) <= 0.05 for _, r in rows]) if rows else None
    nb8 = [r for u in nb_ok for r in u["levels"] if r["n"] == 8 and "old" in r]
    qa4 = np.mean([r["exact"]["stress_L2"] <= 0.5 * r["old"]["stress_L2"] for r in nb8]) if nb8 else None
    op = {}
    for c in ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole"):
        S = json.load(open(os.path.join(HERE, "no_zoo_runs", "final", c, "transolver_film_l2h1_seed0.json")))["qoi_summary"]
        r8 = [r for u in H_ if u["class"] == c and "levels" in u for r in u["levels"] if r["n"] == 8 and "old" in r]
        op[c] = {"operator_stress_mean": S["stress_L2"]["mean"],
                 "fem8_old_mean": float(np.nanmean([r["old"]["stress_L2"] for r in r8])) if r8 else None,
                 "fem8_exact_mean": float(np.nanmean([r["exact"]["stress_L2"] for r in r8])) if r8 else None}
    qa5 = sum(v["fem8_exact_mean"] is not None and v["fem8_exact_mean"] < v["operator_stress_mean"] for v in op.values())
    qa6 = np.mean([r["exact"]["stress_L2"] <= 0.01 for r in nb8]) if nb8 else None
    checks = {"QA1": all(hm_chk) and len(hm_chk) == 2 * 7 * len(LEVELS) and len(nb_ok) >= 0.9 * len(N_),
              "QA2": qa2 is not None and qa2 >= 0.99, "QA3": qa3 is not None and qa3 >= 0.95,
              "QA4": qa4 is not None and qa4 >= 0.25, "QA5": qa5 >= 2, "QA6": qa6 is not None and qa6 >= 0.20}
    H = {}
    for k, v in pre["hypotheses"].items():
        verdict = ("TRUE" if checks[k] else "FALSE") if complete else "INCONCLUSIVE"
        H[k] = {"statement": v["statement"], "verdict": verdict, "prediction": v["prediction"], "p": v["p"],
                "prediction_confirmed": verdict != "INCONCLUSIVE" and (verdict == "TRUE") == v["prediction"]}
    summ = {"units_handmade": len(H_), "units_nb": len(N_), "nb_units_matching_stored": len(nb_ok),
            "handmade_rows_checked": len(hm_chk), "handmade_rows_matching": int(sum(bool(x) for x in hm_chk)),
            "qa2_share": qa2, "qa3_share": qa3, "qa4_share": qa4, "qa6_share": qa6, "qa6_old_share":
            (np.mean([r["old"]["stress_L2"] <= 0.01 for r in nb8]) if nb8 else None), "operator_vs_fem8": op}
    for lvl in LEVELS:
        for setname, U in (("handmade", H_), ("nb", nb_ok)):
            rr = [r for u in U if "levels" in u for r in u["levels"] if r["n"] == lvl and "old" in r]
            if rr:
                summ[f"{setname}_L{lvl}"] = {
                    "stress_old_median": float(np.nanmedian([r["old"]["stress_L2"] for r in rr])),
                    "stress_exact_median": float(np.nanmedian([r["exact"]["stress_L2"] for r in rr])),
                    "H1_old_median": float(np.median([r["old"]["rel_H1"] for r in rr])),
                    "H1_exact_median": float(np.median([r["exact"]["rel_H1"] for r in rr])),
                    "fd_off_points_median": float(np.median([r["n_fd_off"] for r in rr])),
                    "fd_off_share_median": float(np.median([r["n_fd_off"] / r["n_points"] for r in rr]))}
    out = {"preregistration_frozen": pre["frozen_utc"], "complete": complete, "summary": summ, "hypotheses": H}
    json.dump(out, open(os.path.join(HERE, "qa_score.json"), "w"), indent=1, default=float)
    print(json.dumps({k: (v["verdict"], v["prediction_confirmed"]) for k, v in H.items()}))
    return out


def write_exact_files():
    """no_runs/<class>/qoi_fem_coarse_exact.json for the hand-made classes from qa_runs (all 25 test samples): the
    measures of qoi_exact for every row of qoi_fem_coarse.json (the stored rows are reproduced bitwise by the old
    evaluation, QA1), for the paper's Fig. fem_vs_no."""
    for c in HANDMADE:
        U = [u for u in load("handmade") if u["class"] == c]
        if len(U) != 25 or any("error" in u for u in U):
            raise SystemExit(f"STOP: {c} has {len(U)} complete units, expected 25")
        rows = []
        for u in sorted(U, key=lambda u: u["i"]):
            for r in u["levels"]:
                if "old" not in r:
                    rows.append({"i": u["i"], "n": r["n"], "failed": True})
                    continue
                if not r.get("stored_match"):
                    raise SystemExit(f"STOP: {c} {u['i']} n={r['n']}: old evaluation does not reproduce the stored row")
                rows.append({"i": u["i"], "n": r["n"], "n_dof": r["n_dof"], **r["exact"],
                             "nonfinite_stress_fraction": r["exact_nonfinite"]})
        json.dump({"class": c, "evaluation": "qoi_exact.evaluate_fem_exact (round QA, 26 Dec 2026)", "rows": rows},
                  open(os.path.join(HERE, "no_runs", c, "qoi_fem_coarse_exact.json"), "w"), indent=0)
        print(c, len(rows), "rows")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "score", "exact-files"])
    ap.add_argument("--set", default="handmade")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.set, a.workers, log=lambda s: print(time.strftime("%H:%M:%S"), s, flush=True))
    elif a.cmd == "exact-files":
        write_exact_files()
    else:
        score()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    main()
