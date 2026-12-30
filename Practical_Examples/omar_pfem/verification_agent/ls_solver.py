"""Round LS (large-scale study, 30 Dec 2026): Newton's method for the 3D P2 neo-Hookean problems with algebraic
multigrid, for systems too large for a direct factorisation (millions of unknowns).

The discrete problem is exactly that of fem_fast3d.Discretisation3D (same residual, same tangent values, same
free DOFs and loads; built from the 3D solver's own setup), so only the linear solver differs:
  * smoothed-aggregation AMG (pyamg) with the six rigid-body modes of the free DOFs as near-null space, rebuilt for
    every Newton iteration (the tangent changes), as the preconditioner of CG (GMRES if CG fails: near a loss of
    stability the tangent can be indefinite);
  * inexact Newton: the linear tolerance is min(1e-2, max(1e-12, |R|/|R0|)) relative to |R| (forcing term), so early
    iterations are cheap and the final ones accurate; the nonlinear criterion is that of fem_fast3d,
    |R| <= tol |R0| per load step (tol = 1e-10) or |R| < 1e-14;
  * a step that makes J <= 0 at a quadrature point, or a non-finite residual, is halved up to 5 times; if that fails
    the load step fails and the caller retries with more load steps (1, 2, 4, 8, 16, as fem_fast3d does up to 8).

No shared module is changed. Check against the 3D solver on small levels: python -m ...ls_solver check
"""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _rbm(D, S):
    """(m, 6) near-null space of 3D elasticity (three translations, three rotations) at the free DOFs."""
    b = S["b"]
    X = b.doflocs[:, D.free]                     # (3, m) coordinates of the free DOFs
    comp = D.free % 3                            # node i, component c at 3 i + c (fem_fast3d convention)
    m = len(D.free)
    B = np.zeros((m, 6))
    for c in range(3):
        B[comp == c, c] = 1.0
    x, y, z = X
    # rotations about z, x, y: u = w x r
    B[comp == 0, 3], B[comp == 1, 3] = -y[comp == 0], x[comp == 1]
    B[comp == 1, 4], B[comp == 2, 4] = -z[comp == 1], y[comp == 2]
    B[comp == 2, 5], B[comp == 0, 5] = -x[comp == 2], z[comp == 0]
    return B


def _min_J(D, uf, fr):
    _, J, _ = D._kin(uf, fr)
    return float(J.min())


def newton_amg(D, S, nsteps=1, tol=1e-10, max_iter=30, log=None):
    """Newton with AMG-preconditioned Krylov solves on the CPU. Returns (free-DOF solution, statistics)."""
    import pyamg
    import scipy.sparse as sp
    import torch
    B = _rbm(D, S)
    u = torch.zeros(D.m, dtype=torch.float64)
    st = {"newton_iters": [], "krylov_iters": [], "setup_s": 0.0, "solve_s": 0.0, "assemble_s": 0.0, "halvings": 0,
          "gmres_fallbacks": 0}
    for s in range(1, nsteps + 1):
        fr = s / nsteps
        r0 = None
        for it in range(max_iter + 1):
            R = D.residual(u, fr)
            nr = float(R.norm())
            if not np.isfinite(nr):
                raise RuntimeError(f"non-finite residual in load step {s}/{nsteps}")
            r0 = nr if r0 is None else r0
            if nr < 1e-14 or (it > 0 and nr <= tol * r0):
                break
            if it == max_iter:
                raise RuntimeError(f"Newton not converged in load step {s}/{nsteps} (|R|/|R0| = {nr / r0:.2e})")
            t0 = time.perf_counter()
            K = sp.coo_matrix((D.tangent_values(u, fr).numpy(), (D.row.numpy(), D.col.numpy())), shape=(D.m, D.m)).tocsr()
            st["assemble_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            ml = pyamg.smoothed_aggregation_solver(K, B=B, symmetry="symmetric", max_coarse=2000)
            st["setup_s"] += time.perf_counter() - t0
            eta = min(1e-2, max(1e-12, nr / r0))
            b = -R.numpy()
            t0 = time.perf_counter()
            res = []
            du = ml.solve(b, tol=eta, accel="cg", maxiter=1000, residuals=res)
            if not np.isfinite(du).all() or np.linalg.norm(b - K @ du) > 10 * eta * np.linalg.norm(b):
                st["gmres_fallbacks"] += 1
                res = []
                du = ml.solve(b, tol=eta, accel="gmres", maxiter=1000, residuals=res)
            st["solve_s"] += time.perf_counter() - t0
            st["krylov_iters"].append(len(res) - 1)
            du = torch.tensor(du)
            a = 1.0
            for _ in range(6):
                un = u + a * du
                if _min_J(D, un, fr) > 0 and torch.isfinite(D.residual(un, fr)).all():
                    break
                a *= 0.5
                st["halvings"] += 1
            else:
                raise RuntimeError(f"no admissible step in load step {s}/{nsteps}")
            u = un
        st["newton_iters"].append(it)
        if log:
            log(f"load step {s}/{nsteps}: {it} Newton iterations, |R|/|R0| = {nr / r0:.2e}")
    return u, st


def solve(prob, n, grading=None, log=None, steps_ladder=(1, 2, 4, 8, 16)):
    """The 3D problem at level n (optionally graded) by Newton-AMG; returns the full DOF vector of the 3D solver's
    numbering, the setup S, the seconds of the Newton solve and the statistics."""
    from omar_pfem.verification_agent import fem_fast3d as F3
    t0 = time.perf_counter()
    if grading is not None:
        prob._grading_for_setup = grading
    S = F3.setup_of(prob, n) if grading is None else _setup_graded(prob, n, grading)
    D = F3.Discretisation3D(S, "cpu")
    t_setup = time.perf_counter() - t0
    last = None
    for steps in steps_ladder:
        try:
            t0 = time.perf_counter()
            uf, st = newton_amg(D, S, steps, log=log)
            st.update({"load_steps": steps, "newton_s": time.perf_counter() - t0, "setup_problem_s": t_setup,
                       "n_free": int(D.m), "n_dof": int(D.N)})
            return D.full(uf, 1.0).numpy(), S, st
        except RuntimeError as e:
            last = str(e)
            if log:
                log(f"{steps} load steps failed: {last}")
    raise RuntimeError(f"ls_solver: no convergence with up to {steps_ladder[-1]} load steps ({last})")


def _setup_graded(prob, n, grading):
    """setup_of for general3d bodies with a graded mesh (general3d.solve's grading argument)."""
    prob._setup_only = True
    try:
        prob.solve(n, None, grading)
    finally:
        prob._setup_only = False
    return prob.last_setup


def check(log=print):
    """Newton-AMG against the 3D solver itself (general3d / geometry3d_nh, direct solves) on small levels of two
    bodies: relative difference of the full DOF vectors must be <= 1e-6."""
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_zoo3d as Z
    out = {}
    for cls, n in (("C5_grooved_shaft", 4), ("C6_L_bracket_bolt", 4), ("C2_cube_spherical_cavity", 4)):
        C = Z.CLASSES3D[cls]
        p = [C["box"][k][1] if k not in ("nu",) else C["box"][k][0] for k in C["names"]]     # large load corner
        prob = Z.make(C["description"](p))
        t0 = time.perf_counter()
        r = Z._solve_level(prob, n)
        t_ref = time.perf_counter() - t0
        u_ref = prob.last_solution["u"]
        u, S, st = solve(prob, n)
        d = float(np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref))
        out[cls] = {"n": n, "params": p, "n_dof": int(u.size), "rel_diff_to_3d_solver": d, "pass": d <= 1e-6,
                    "load_steps": st["load_steps"], "newton_iters": st["newton_iters"], "krylov_iters": st["krylov_iters"],
                    "seconds_newton_amg": st["newton_s"], "seconds_3d_solver": t_ref, "failed_3d_solver": bool(r.get("failed"))}
        log(f"{cls}: {out[cls]}")
    json.dump(out, open(os.path.join(HERE, "ls_solver_check.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["check"]:
        check()
