"""Round LP (26 Dec 2026): a robust load path for the generated classes that the production solver could not do.

Why: in round NB, 918 of the 5,000 new classes were excluded (knowledge_experiment_nb.json, 'excluded'): 705 with
"J <= 0" during the load path, 113 with a load step whose Newton iteration did not converge, 100 without a verified
reference. The production solver (gpu_fem_assessment.solve_skfem_pardiso) takes full Newton steps with no line search
and stops at the first iterate with det F <= 0 anywhere; the caller (dataset_platform.solve) only retries with more,
equal load steps (4 ... 64). A full Newton step that overshoots into det F <= 0 is a property of the iteration, not of
the problem: the discrete neo-Hookean energy is infinite at det F = 0, so an energy minimiser has det F > 0 at every
quadrature point. This module therefore keeps the SAME discrete problem (same mesh, same P2 basis, same 12-point
quadrature, same load vector, same convergence test) and changes only how the equilibrium is reached:

  1. Newton with a backtracking line search: the step is halved until det F > 0 at every quadrature point and the
     potential energy decreases (Armijo, c = 1e-4) when the Newton direction is a descent direction
     (Escobar et al. 2003 and Garanzha et al. 2021 for admissibility; Nocedal & Wright, ch. 3, for the line search);
  2. adaptive load increments: a load step that fails is halved and restarted from the last converged state, and an
     easy step (at most 6 Newton iterations) doubles the next increment, never above 1/4 of the load (the production
     solver's first try); the smallest increment is 1/4096 of the load;
  3. a stability check at the converged final state: the inertia of the condensed tangent from a symmetric sparse
     LU factorisation with diagonal pivots (Sylvester's law of inertia), so a negative eigenvalue (an unstable,
     non-minimising equilibrium) is reported instead of being stored as a reference.

The production solver is not changed. The convergence test is the production one: |R| <= 1e-10 |R0| (R0 = residual at
the start of the load step) or a Newton update at round-off level, at most 30 iterations per load step.

    solve_robust(prob, L)            -> u, info   (same call as solve_skfem_pardiso, nsteps ignored)
    solve(cls, p, n, mesh)            -> as dataset_platform.solve, with the robust path
"""
import math
import time

import numpy as np

MAX_IT = 30
TOL_R = 1e-10
TOL_DU = 1e-12
ARMIJO = 1e-4
MAX_HALVINGS = 30
MIN_FRAC = 1.0 / 4096
FIRST_FRAC = 0.25
EASY_IT = 6


class LoadPathError(RuntimeError):
    """kind: 'collapse' (load increment below MIN_FRAC), 'unstable' (negative tangent eigenvalue), 'other'.
    lam_ok: last load fraction with a converged (and, when tracked, stable) state; lam_bad: the failing one."""
    def __init__(self, msg, kind="other", lam_ok=None, lam_bad=None, detail=None):
        super().__init__(msg)
        self.kind, self.lam_ok, self.lam_bad, self.detail = kind, lam_ok, lam_bad, detail or {}


def _forms(prob, b):
    import skfem as fem
    from omar_pfem.verification_agent.pipeline2d_nh import _kin
    mu, lam = prob.mu, prob.lame
    mat = None
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":
        from omar_pfem.verification_agent.materials2d import material_of
        mat = material_of(prob)

    if mat is None:
        @fem.LinearForm
        def internal(v, w):
            F, J, Fit = _kin(w["U"].grad)
            return np.einsum("ij...,ij...->...", mu * (F - Fit) + lam * np.log(J) * Fit, v.grad)

        @fem.BilinearForm
        def tangent(du, v, w):
            F, J, Fit = _kin(w["U"].grad)
            lnJ = np.log(J)
            dF, gv = du.grad, v.grad
            return (mu * np.einsum("ij...,ij...->...", dF, gv)
                    + (mu - lam * lnJ) * np.einsum("il...,kj...,kl...,ij...->...", Fit, Fit, dF, gv)
                    + lam * np.einsum("ij...,ij...->...", Fit, gv) * np.einsum("kl...,kl...->...", Fit, dF))

        def energy_density(F, J):
            lnJ = np.log(J)
            return mu / 2 * (np.einsum("ij...,ij...->...", F, F) + 1 - 3 - 2 * lnJ) + lam / 2 * lnJ ** 2

        def residual(Uf, F):
            return fem.asm(internal, b, U=Uf)

        def stiffness(Uf, F):
            return fem.asm(tangent, b, U=Uf)
    else:
        @fem.LinearForm
        def internal_q(v, w):
            return np.einsum("ij...,ij...->...", w["Pq"], v.grad)

        @fem.BilinearForm
        def tangent_q(du, v, w):
            return np.einsum("ijkl...,kl...,ij...->...", w["Aq"], du.grad, v.grad)

        def energy_density(F, J):
            return mat.W(F)

        def residual(Uf, F):
            return fem.asm(internal_q, b, Pq=mat.P(F))

        def stiffness(Uf, F):
            return fem.asm(tangent_q, b, Aq=mat.A(F))
    return _kin, energy_density, residual, stiffness


def inertia(K):
    """(negative, zero, positive) eigenvalue counts of a symmetric sparse matrix from an LU factorisation with
    symmetric (diagonal) pivoting: K = P^T L U P with U = D L^T, so the signs of diag(U) give the inertia."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    lu = splu(sp.csc_matrix(K), permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
              options={"SymmetricMode": True})
    if not np.array_equal(lu.perm_r, lu.perm_c):
        raise LoadPathError("stability check: LU pivoting was not symmetric, inertia undefined")
    d = lu.U.diagonal()
    tol = 1e-12 * np.abs(d).max()
    return int((d < -tol).sum()), int((np.abs(d) <= tol).sum()), int((d > tol).sum())


def smallest_eig(K):
    """Eigenvalue of K closest to zero (shift-invert Lanczos), relative to the median |diagonal|."""
    from scipy.sparse.linalg import eigsh
    d = np.median(np.abs(K.diagonal()))
    v = eigsh(K, k=1, sigma=-1e-8 * d, which="LM", return_eigenvectors=False)
    return float(v[0] / d)


def solve_robust(prob, L, nsteps=None, stability=True, track_stability=False):
    """Equilibrium of the full load by the robust path. Returns u and info; raises LoadPathError with a reason.
    track_stability: inertia of the tangent after every converged increment; the path stops (kind 'unstable') at
    the first increment whose converged state has a negative eigenvalue: beyond it the load-controlled path is no
    longer a minimiser, so it is not a valid reference."""
    import pypardiso
    import skfem as fem
    b, D = L["bv"], L["D"]
    free = np.setdiff1d(np.arange(b.N), D)
    _kin, Wd, residual, stiffness = _forms(prob, b)
    fext_full = L["fext"]
    t0 = time.perf_counter()
    info = {"increments": [], "rejected": [], "newton_iterations": 0, "backtracks": 0, "non_descent_steps": 0}

    def state(u):
        Uf = b.interpolate(u)
        F, J, _ = _kin(Uf.grad)
        return Uf, F, J

    def potential(u, F, J, fext):
        return float((Wd(F, J) * b.dx).sum() - fext @ u)

    def newton(u0, lam_t):
        fext = fext_full * lam_t
        u = u0.copy()
        Uf, F, J = state(u)
        if not np.all(J > 0):
            return None, "start state not admissible", 0
        r0, last_du = None, np.inf
        for it in range(MAX_IT + 1):
            R = residual(Uf, F) - fext
            R[D] = 0.0
            nr = float(np.linalg.norm(R))
            if not np.isfinite(nr):
                return None, "non-finite residual", it
            r0 = nr if r0 is None else r0
            if it > 0 and (nr <= TOL_R * r0 or last_du <= TOL_DU * max(float(np.linalg.norm(u)), 1e-30)):
                return u, None, it
            if it == MAX_IT:
                return None, f"Newton not converged in {MAX_IT} iterations: |R|/|R0| = {nr / max(r0, 1e-300):.1e}", it
            K = stiffness(Uf, F)
            du = fem.solve(*fem.condense(K, -R, D=D), solver=lambda A, rhs: pypardiso.spsolve(A.tocsr(), rhs))
            if not np.all(np.isfinite(du)):
                return None, "non-finite Newton update", it
            slope = float(R @ du)               # directional derivative of the potential along du
            descent = slope < 0
            if not descent:
                info["non_descent_steps"] += 1
            pi0 = potential(u, F, J, fext) if descent else None
            alpha, ok = 1.0, False
            for _ in range(MAX_HALVINGS):
                ut = u + alpha * du
                Uft, Ft, Jt = state(ut)
                if np.all(Jt > 0):
                    if not descent or potential(ut, Ft, Jt, fext) <= pi0 + ARMIJO * alpha * slope:
                        ok = True
                        break
                alpha *= 0.5
                info["backtracks"] += 1
            if not ok:
                return None, "line search failed (no admissible decrease)", it
            u, Uf, F, J = ut, Uft, Ft, Jt
            last_du = float(np.linalg.norm(alpha * du))
            info["newton_iterations"] += 1
        return None, "unreachable", MAX_IT

    u = np.zeros(b.N)
    lam, dlam = 0.0, FIRST_FRAC
    while lam < 1.0 - 1e-15:
        dl = min(dlam, 1.0 - lam)
        un, why, its = newton(u, lam + dl)
        if un is None:
            info["rejected"].append({"from": lam, "increment": dl, "reason": why})
            dlam = dl / 2
            if dlam < MIN_FRAC:
                det = {}
                try:                                 # how close the last converged state is to a singular tangent
                    Uf, F, J = state(u)
                    det["smallest_eig_rel"] = smallest_eig(stiffness(Uf, F).tocsr()[free][:, free])
                except Exception as e:               # noqa: BLE001
                    det["smallest_eig_error"] = str(e)[:100]
                raise LoadPathError(f"increment below 1/{round(1 / MIN_FRAC)} at load fraction {lam:.4f}: {why}",
                                    "collapse", lam, lam + dl, det)
            continue
        if track_stability:
            Uf, F, J = state(un)
            neg, zero, pos = inertia(stiffness(Uf, F).tocsr()[free][:, free])
            if neg or zero:
                raise LoadPathError(f"stability lost between load fractions {lam:.4f} and {lam + dl:.4f} "
                                    f"(tangent: {neg} negative, {zero} zero eigenvalues)", "unstable", lam, lam + dl,
                                    {"negative": neg, "zero": zero})
        u, lam = un, lam + dl
        info["increments"].append(dl)
        dlam = min(2 * dl, FIRST_FRAC) if its <= EASY_IT else dl
    Uf, F, J = state(u)
    info["min_detF"] = float(J.min())
    info["seconds"] = time.perf_counter() - t0
    info["n_increments"] = len(info["increments"])
    info["n_rejected"] = len(info["rejected"])
    if stability:
        t1 = time.perf_counter()
        K = stiffness(Uf, F)
        neg, zero, pos = inertia(K.tocsr()[free][:, free])
        info["stability"] = {"negative": neg, "zero": zero, "positive": pos, "stable": neg == 0 and zero == 0,
                             "seconds": time.perf_counter() - t1}
        if not info["stability"]["stable"]:
            raise LoadPathError(f"unstable equilibrium at the full load: tangent inertia {info['stability']}",
                                "unstable", None, 1.0, info["stability"])
    info["peak_mem_mb"] = None
    return u, info


def solve(cls, p, n, mesh="uniform", stability=True, track_stability=True):
    """dataset_platform.solve with the robust path (same level construction; one attempt, no step retries)."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    prob = G2.make(P.CLASSES[cls]["description"](p))
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    lev = GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None,
                   straight=straight and mesh == "graded")
    t0 = time.perf_counter()
    u, info = solve_robust(prob, lev, stability=stability, track_stability=track_stability)
    sec = time.perf_counter() - t0
    if not np.all(np.isfinite(u)):
        raise LoadPathError("non-finite solution")
    return {"level": lev, "u": u, "seconds": sec, "load_steps": info["n_increments"], "robust": info,
            "qois": {k: float(v) for k, v in GA.qois(prob, lev, u).items()}}


def production_compatible(prob, L, nsteps=4):
    """Drop-in for gpu_fem_assessment.solve_skfem_pardiso(prob, L, nsteps) inside this round's processes only
    (no_qoi.fem, dataset_platform._gen_one): the robust path, the stability check, the same return shape."""
    u, info = solve_robust(prob, L, stability=True, track_stability=True)
    return u, {"seconds": info["seconds"], "newton_iterations": info["newton_iterations"], "peak_mem_mb": None,
               "robust": info}


def fingerprint():
    import hashlib
    import os
    h = hashlib.sha256(open(os.path.abspath(__file__), "rb").read())
    return h.hexdigest()
