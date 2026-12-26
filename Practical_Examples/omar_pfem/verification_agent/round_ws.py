"""Round WS (26 Dec 2026): neural-operator warm starts on the platform (pre-registration ws_preregistration.json).

NOWS (Eshaghi, Anitescu, Valizadeh, Wang, Zhuang, Rabczuk, CMAME 458 (2026) 118989) and WINO (Zhu, Wang, Zhang,
Rabczuk, CMAME 2026, arXiv:2605.24651, code github.com/bokai-zhu/WINO, script NOWS.py: one load step from the
operator's output against the cold load-step loop) start the nonlinear solver from a neural-operator prediction.
WINO reports, on phi-FEM grids, a nonlinear solve of 2.44 +- 1.09 s cold and 0.47 +- 0.16 s warm (elliptical case).
Here the same idea on body-fitted graded P2 meshes with the 633 supervised operator predictions of round CE.

Warm: the prediction with the supports imposed, repaired if inverted (admissible_repair2, as round NC), then Newton
with the FULL load in one step, damped (alpha = 1, 1/2, ..., 1/32, the first with det F > 0 at every quadrature
point), at most 30 iterations, converged when |R| <= 1e-10 |f_ext| / 4 (the production solver's relative 1e-10 in
its last of 4 load steps) or the update is at round-off (1e-12 |u|), as gpu_fem_assessment.solve_skfem_pardiso.
Cold: the production solver (solve_skfem_pardiso with the step fallback 4, 8, ..., 64), re-run in the same process
right before the warm solve of the same sample (once per test sample, cached). Both are checked against the stored
reference (relative L2, no_data.rel_l2): a converged solution farther than 1e-6 is another equilibrium.
Not counted: the operator's inference (CPU DeepONet, milliseconds) and its training and data.

    python -m omar_pfem.verification_agent.round_ws run [--limit N]   -> ws_runs/ (resumable)
    python -m omar_pfem.verification_agent.round_ws score             -> ws_score.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from omar_pfem.verification_agent import round_ce as CE
from omar_pfem.verification_agent import round_ncqc as NQ

HERE = CE.HERE
OUT = os.path.join(HERE, "ws_runs")
ALPHAS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125)
MAX_IT = 30
SAME = 1e-6


def _solver():
    import pypardiso
    return lambda A, rhs: pypardiso.spsolve(A.tocsr(), rhs)


def cold(cls, i):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent import no_data as D
    path = os.path.join(OUT, "_cold", f"{cls}__{i}.json")
    if os.path.exists(path):
        return json.load(open(path))
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    prob, lev = CE.stored_level(cls, i, Z)
    t0 = time.perf_counter()
    r = {"class": cls, "i": i, "host": os.uname().nodename, "converged": False}
    for steps in P.STEPS:
        try:
            u, info = GA.solve_skfem_pardiso(prob, lev, nsteps=steps)
            if np.all(np.isfinite(u)):
                r |= {"converged": True, "steps": steps, "newton_iterations": info["newton_iterations"]}
                r["rel_diff_stored"] = float(D.rel_l2(Z[f"nodes_{i}"], Z[f"elements_{i}"], u[lev["vmap"]], Z[f"u_{i}"]))
                break
        except Exception:                                   # noqa: PERF203
            pass
    r["seconds"] = time.perf_counter() - t0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path + ".tmp", "w"), indent=0)
    os.replace(path + ".tmp", path)
    return r


def warm(prob, lev, nodes, elems, u0):
    """Damped full-load Newton from the nodal field u0 (supports already imposed)."""
    import skfem as fem
    from omar_pfem.verification_agent import admissible_repair2 as AR2
    from omar_pfem.verification_agent import robust_load_path as RL
    b, Dd = lev["bv"], np.asarray(lev["D"]).ravel()
    kin, _, residual, stiffness = RL._forms(prob, b)
    solve = _solver()
    out = {"repair_seconds": 0.0}
    t0 = time.perf_counter()
    U = np.zeros(b.N)
    U[lev["vmap"]] = u0
    U[Dd] = 0.0

    def detmin(V):
        Uf = b.interpolate(V)
        F, J, _ = kin(Uf.grad)
        return float(J.min()), Uf, F
    jm, Uf, F = detmin(U)
    out["inverted_qp_start"] = jm <= 0
    if jm <= 0:
        t1 = time.perf_counter()
        ur, info = AR2.repair(nodes, elems, U[lev["vmap"]], prob)
        out["repair_seconds"] = time.perf_counter() - t1
        out["repair_success"] = bool(info.get("success"))
        if not info.get("success"):
            out |= {"converged": False, "failure": "repair", "iterations": 0, "seconds": time.perf_counter() - t0}
            return out, None
        U = np.zeros(b.N)
        U[lev["vmap"]] = ur
        jm, Uf, F = detmin(U)
    fext = np.array(lev["fext"], float)
    fext[Dd] = 0.0
    tol = 1e-10 * float(np.linalg.norm(fext)) / 4
    its, last_du, hist, alphas = 0, np.inf, [], []
    out["converged"] = False
    for it in range(MAX_IT + 1):
        R = residual(Uf, F) - lev["fext"]
        R[Dd] = 0.0
        nr = float(np.linalg.norm(R))
        hist.append(nr)
        if nr <= tol or last_du <= 1e-12 * max(float(np.linalg.norm(U)), 1e-30):
            out["converged"] = True
            break
        if it == MAX_IT or not np.isfinite(nr):
            out["failure"] = "iterations" if np.isfinite(nr) else "nonfinite"
            break
        K = stiffness(Uf, F)
        du = fem.solve(*fem.condense(K, -R, D=Dd), solver=solve)
        for a in ALPHAS:
            jm, Uf_t, F_t = detmin(U + a * du)
            if jm > 0:
                break
        else:
            out["failure"] = "no admissible step"
            break
        U, Uf, F = U + a * du, Uf_t, F_t
        last_du = a * float(np.linalg.norm(du))
        alphas.append(a)
        its += 1
    out |= {"iterations": its, "seconds": time.perf_counter() - t0, "residual_history": hist, "alphas": alphas,
            "tolerance": tol}
    return out, U[lev["vmap"]]


def unit(cls, f, src, i):
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_data as D
    path = os.path.join(OUT, f"{cls}__{src}__{i}.json")
    if os.path.exists(path):
        return json.load(open(path))
    c = cold(cls, i)
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
    prob, lev = CE.stored_level(cls, i, Z)
    if not np.allclose(u_ref[lev["fixed"]], 0.0, atol=1e-14):
        raise SystemExit(f"STOP: {cls} test {i}: the stored reference is not zero on the supports")
    pred = np.load(f)[f"pred_{i}"]
    if pred.shape != u_ref.shape:
        raise SystemExit(f"STOP: {f} pred_{i} shape {pred.shape} != reference {u_ref.shape}")
    u0 = pred.copy()
    u0[lev["fixed"]] = 0.0
    w, uw = warm(prob, lev, nodes, elems, u0)
    r = {"class": cls, "source": src, "file": os.path.relpath(f, CE.REPO), "i": i, "host": os.uname().nodename,
         "true_rel_L2_start": D.rel_l2(nodes, elems, pred, u_ref), "warm": w, "cold": c}
    if uw is not None and w["converged"]:
        r["warm"]["rel_diff_stored"] = float(D.rel_l2(nodes, elems, uw, u_ref))
    os.makedirs(OUT, exist_ok=True)
    json.dump(r, open(path + ".tmp", "w"), indent=0, default=float)
    os.replace(path + ".tmp", path)
    return r


def run(limit=None, log=print):
    U = NQ.units()
    if len(U) != 633:
        raise SystemExit(f"STOP: {len(U)} units, expected 633 (round CE sources)")
    t = time.time()
    for k, u in enumerate(U[:limit] if limit else U):
        r = unit(*u)
        if (k + 1) % 10 == 0:
            w = r["warm"]
            log(f"{k + 1}/{len(U)} ({time.time() - t:.0f} s); last {u[0]} {u[2]} {u[3]}: warm "
                f"{'ok' if w['converged'] else w.get('failure')} {w['iterations']} it {w['seconds']:.2f} s, "
                f"cold {r['cold']['seconds']:.2f} s")


def load():
    out = []
    for cls, f, src, i in NQ.units():
        p = os.path.join(OUT, f"{cls}__{src}__{i}.json")
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def score(log=print):
    rows = load()
    if len(rows) != 633:
        raise SystemExit(f"STOP: {len(rows)} of 633 units in ws_runs")
    ok = lambda r: r["warm"]["converged"] and r["warm"].get("rel_diff_stored", np.inf) <= SAME
    conv = [r for r in rows if r["warm"]["converged"]]
    other = [r for r in conv if r["warm"]["rel_diff_stored"] > SAME]
    # cost of the warm path: repair + Newton; a failed warm start falls back to the cold solve (both paid)
    cost = np.array([r["warm"]["seconds"] + (0.0 if ok(r) else r["cold"]["seconds"]) for r in rows])
    cold_s = np.array([r["cold"]["seconds"] for r in rows])
    best = [r for r in rows if r["source"] == "cpu_0_ep200"]
    worst = [r for r in rows if r["source"] == "cpu_0_ep5"]
    by_src = {}
    for s in sorted({r["source"] for r in rows}):
        R = [r for r in rows if r["source"] == s]
        by_src[s] = {"n": len(R), "same_equilibrium_share": float(np.mean([ok(r) for r in R])),
                     "iterations_median": float(np.median([r["warm"]["iterations"] for r in R if ok(r)] or [np.nan])),
                     "time_ratio_median": float(np.median([(r["warm"]["seconds"] + (0 if ok(r) else r["cold"]["seconds"]))
                                                           / r["cold"]["seconds"] for r in R]))}
    summ = {"n": len(rows), "converged": len(conv), "same_equilibrium": sum(ok(r) for r in rows),
            "other_equilibrium": len(other), "failures": {k: sum(1 for r in rows if r["warm"].get("failure") == k)
                                                          for k in ("repair", "iterations", "nonfinite",
                                                                    "no admissible step")},
            "time_ratio_median": float(np.median(cost / cold_s)), "time_ratio_mean_of_sums": float(cost.sum() / cold_s.sum()),
            "warm_iterations_median": float(np.median([r["warm"]["iterations"] for r in rows if ok(r)])),
            "cold_iterations_median": float(np.median([r["cold"]["newton_iterations"] for r in rows
                                                       if r["cold"]["converged"]])),
            "cold_rel_diff_stored_max": float(max(r["cold"].get("rel_diff_stored", 0) for r in rows)),
            "best_iterations_median": float(np.median([r["warm"]["iterations"] for r in best if ok(r)] or [np.nan])),
            "worst_same_share": float(np.mean([ok(r) for r in worst])), "by_source": by_src}
    pre = json.load(open(os.path.join(HERE, "ws_preregistration.json")))
    H = pre["hypotheses"]
    v = {"WS1": summ["same_equilibrium"] >= 0.9 * len(rows), "WS2": summ["time_ratio_median"] <= 0.5,
         "WS3": summ["best_iterations_median"] <= 5, "WS4": summ["worst_same_share"] >= 0.8,
         "WS5": summ["other_equilibrium"] == 0}
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "ws_score.json"), "w"), indent=1)
    log("WS: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items()))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    run(a.limit) if a.cmd == "run" else score()


if __name__ == "__main__":
    main(sys.argv[1:])
