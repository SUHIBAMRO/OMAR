"""Mixed displacement-pressure formulation for nearly incompressible neo-Hookean material in 3D
(3 Dec 2026; extends mixed2d.py; pre-registration mixed3d_preregistration.json, frozen before this
file was written).

    W(u, p) = mu/2 (tr C - 3 - 2 ln J) + p ln J - p^2 / (2 lam)
Taylor-Hood P2/P1 tetrahedra. Residuals and tangent (as 2D, 3 x 3):
    R_u = int (mu (F - F^-T) + p F^-T) : grad v,       R_p = int (ln J - g - p / lam) q,
    K_uu = int grad du : [mu d_ik d_jl + (mu - p) Fit_il Fit_kj] : grad v,
    K_up = int q F^-T : grad v,   K_pp = -int dp q / lam.
Displacement-only: p = lam (ln J - g) with the extra term lam (Fit : grad v)(Fit : grad du).

    python -m omar_pfem.verification_agent.mixed3d mms
"""
import json
import os
import sys
import time

import numpy as np
import skfem as fem
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
L = 10.0


def _kin(grad):
    F = grad + np.eye(3)[:, :, None, None]
    c = np.empty_like(F)                                  # cofactor matrix
    c[0, 0] = F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1]
    c[0, 1] = F[1, 2] * F[2, 0] - F[1, 0] * F[2, 2]
    c[0, 2] = F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0]
    c[1, 0] = F[0, 2] * F[2, 1] - F[0, 1] * F[2, 2]
    c[1, 1] = F[0, 0] * F[2, 2] - F[0, 2] * F[2, 0]
    c[1, 2] = F[0, 1] * F[2, 0] - F[0, 0] * F[2, 1]
    c[2, 0] = F[0, 1] * F[1, 2] - F[0, 2] * F[1, 1]
    c[2, 1] = F[0, 2] * F[1, 0] - F[0, 0] * F[1, 2]
    c[2, 2] = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    J = F[0, 0] * c[0, 0] + F[0, 1] * c[0, 1] + F[0, 2] * c[0, 2]
    return F, J, c / J                                    # F^-T = cof(F) / J


class Manufactured3D:
    """u_e = curl A, A_i = a sin(.) sin(.) sin(.) with distinct phases (divergence-free to first
    order), amplitude for a peak Green-Lagrange strain (Frobenius norm) of 5%; independent bounded
    pressure p_e = 0.5 mu cos cos cos; constraint source g = ln J(u_e) - p_e / lam. Load fraction f:
    (f u_e, f p_e) is exact with the body force, traction and source evaluated at f."""

    def __init__(self, mu, lam, strain=0.05, L=L):
        x, y, z, a, s = sp.symbols("x y z a s", real=True)
        k = 1.3 * sp.pi / L
        ph = [(0.3, 0.2, 0.1), (0.5, 0.4, 0.7), (0.9, 0.6, 0.2)]
        A = [a * sp.sin(k * x + sp.Float(p[0])) * sp.sin(k * y + sp.Float(p[1])) * sp.sin(k * z + sp.Float(p[2]))
             for p in ph]
        X = (x, y, z)
        u = [sp.diff(A[2], y) - sp.diff(A[1], z), sp.diff(A[0], z) - sp.diff(A[2], x),
             sp.diff(A[1], x) - sp.diff(A[0], y)]
        Gm = sp.Matrix(3, 3, lambda i, j: sp.diff(u[i], X[j]))
        F = sp.eye(3) + Gm
        J = F.det()
        cof = F.adjugate().T
        p = s * sp.Rational(1, 2) * mu * sp.cos(k * x + sp.Rational(7, 10)) * sp.cos(k * y + sp.Rational(1, 10)) \
            * sp.cos(k * z + sp.Rational(3, 10))
        Pm = mu * F + (p - mu) * cof / J
        b = [-sum(sp.diff(Pm[i, j], X[j]) for j in range(3)) for i in range(3)]
        Egl = (F.T * F - sp.eye(3)) / 2
        args = (x, y, z, a, s)
        lf = lambda e: sp.lambdify(args, e, "numpy", cse=True)
        self._u = lf(sp.Matrix(u))
        self._g = lf(Gm)
        self._p = lf(p)
        self._src = lf(sp.log(J) - p / lam)
        self._P = lf(Pm)
        self._b = lf(sp.Matrix(b))
        en = lf(sp.sqrt(sum(Egl[i, j] ** 2 for i in range(3) for j in range(3))))
        gg = np.linspace(0, L, 31)
        Xg = np.meshgrid(gg, gg, gg, indexing="ij")
        lo, hi = 0.0, 0.5 * L
        for _ in range(50):
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if np.nanmax(np.abs(en(*Xg, m, 0.0))) > strain else (m, hi)
        self.amp = 0.5 * (lo + hi)

    def _ev(self, fn, x, frac, shape=None):
        v = fn(x[0], x[1], x[2], self.amp * frac, frac)
        if shape is None:
            return np.asarray(v, float) * np.ones_like(x[0])
        return np.array([[np.asarray(v[i][j], float) * np.ones_like(x[0]) for j in range(shape[1])]
                         for i in range(shape[0])])

    def u(self, x, frac=1.0):
        return self._ev(self._u, x, frac, (3, 1))[:, 0]

    def grad(self, x):
        return self._ev(self._g, x, 1.0, (3, 3))

    def p(self, x, frac=1.0):
        return self._ev(self._p, x, frac)

    def g(self, x, frac=1.0):
        return self._ev(self._src, x, frac)

    def body(self, x, frac=1.0):
        return self._ev(self._b, x, frac, (3, 1))[:, 0]

    def traction(self, x, n, frac=1.0):
        P = self._ev(self._P, x, frac, (3, 3))
        return np.einsum("ij...,j...->i...", P, n)


def solve(n, nu, formulation="mixed", mms=None, E=50.0):
    import pypardiso
    import scipy.sparse as spr
    t0 = time.time()
    g = np.linspace(0, L, n + 1)
    msh = fem.MeshTet.init_tensor(g, g, g)
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    io = 6
    bu = fem.Basis(msh, fem.ElementVector(fem.ElementTetP2()), intorder=io)
    mixed = formulation == "mixed"
    bp = fem.Basis(msh, fem.ElementTetP1(), intorder=io) if mixed else None
    X = bu.global_coordinates().value
    clamp = np.intersect1d(msh.facets_satisfying(lambda x: x[0] < 1e-9), msh.boundary_facets())
    other = np.setdiff1d(msh.boundary_facets(), clamp)
    D = bu.get_dofs(facets=clamp).all()
    fb = fem.FacetBasis(msh, bu.elem, intorder=io, facets=other)
    comp = np.zeros(bu.N, int)
    for c, idx in enumerate(bu.split_indices()):
        comp[idx] = c

    def dirichlet_values(fr):
        ue = mms.u(bu.doflocs[:, D], fr)
        return ue[comp[D], np.arange(D.size)]

    # kinematics evaluated once per Newton iterate and passed to the forms as fields
    @fem.LinearForm
    def r_u(v, w):
        return np.einsum("ij...,ij...->...", w["PK"], v.grad)

    @fem.BilinearForm
    def k_uu(du, v, w):
        Fit, dF, gv = w["Fit"], du.grad, v.grad
        a = np.einsum("il...,kl...->ik...", Fit, dF)          # Fit dF^T ... contracted below
        out = mu * np.einsum("ij...,ij...->...", dF, gv) + w["MP"] * np.einsum("ik...,kj...,ij...->...", a, Fit, gv)
        if not mixed:
            out = out + lam * np.einsum("ij...,ij...->...", Fit, gv) * np.einsum("kl...,kl...->...", Fit, dF)
        return out

    @fem.BilinearForm
    def k_up(dp, v, w):
        return dp * np.einsum("ij...,ij...->...", w["Fit"], v.grad)

    @fem.LinearForm
    def r_p(q, w):
        return w["RP"] * q

    @fem.BilinearForm
    def k_pp(dp, q, w):
        return -dp * q / lam

    def fields(U, G, P):
        F, J, Fit = _kin(U.grad)
        pc = P if mixed else lam * (np.log(J) - G)
        kw = {"PK": mu * (F - Fit) + pc * Fit, "Fit": Fit, "MP": mu - pc}
        if mixed:
            kw["RP"] = np.log(J) - G - P / lam
        return J, kw

    def external(fr):
        b = mms.body(X, fr)
        f = fem.asm(fem.LinearForm(lambda v, w: sum(b[i] * v.value[i] for i in range(3))), bu)
        f += fem.asm(fem.LinearForm(lambda v, w: sum(mms.traction(w.x, w.n, fr)[i] * v.value[i]
                                                     for i in range(3))), fb)
        return f

    Nu, Np = bu.N, (bp.N if mixed else 0)
    Kpp = fem.asm(k_pp, bp) if mixed else None
    free = np.setdiff1d(np.arange(Nu + Np), D)

    def attempt(nsteps):
        u, p = np.zeros(Nu), np.zeros(Np)
        hist = []
        for s in range(1, nsteps + 1):
            fr = s / nsteps
            u[D] = dirichlet_values(fr)
            fext = external(fr)
            G = mms.g(X, fr)
            r0 = None
            for it in range(31):
                U = bu.interpolate(u)
                J, kw = fields(U, G, np.asarray(bp.interpolate(p).value) if mixed else None)
                if not np.all(J > 0):
                    return None, None, hist + [[s, it, "J<=0"]]
                Ru = fem.asm(r_u, bu, **kw) - fext
                Ru[D] = 0.0
                R = np.concatenate([Ru, fem.asm(r_p, bp, **kw)]) if mixed else Ru
                nr = float(np.linalg.norm(R))
                r0 = nr if r0 is None else r0
                if it > 0 and nr <= 1e-10 * max(r0, 1e-30):
                    break
                if it == 30 or not np.isfinite(nr):
                    return None, None, hist + [[s, it, "no convergence"]]
                Kuu = fem.asm(k_uu, bu, **kw)
                if mixed:
                    Kup = fem.asm(k_up, bp, bu, **kw)
                    K = spr.bmat([[Kuu, Kup], [Kup.T, Kpp]]).tocsr()
                else:
                    K = Kuu.tocsr()
                d = np.zeros(Nu + Np)
                d[free] = pypardiso.spsolve(K[free][:, free].tocsr(), -R[free])
                u += d[:Nu]
                if mixed:
                    p += d[Nu:]
            hist.append([s, it, nr])
        return u, p, hist

    nsteps = 4
    while True:
        u, p, hist = attempt(nsteps)
        if u is not None or nsteps >= 64:
            break
        nsteps *= 2
    row = {"n": n, "formulation": formulation, "nu": nu, "n_dof": int(Nu + Np), "load_steps": nsteps,
           "n_elem": int(msh.t.shape[1]), "h": L / n}
    if u is None:
        row.update(failed=True, newton=hist[-2:], seconds=time.time() - t0)
        return row
    U = bu.interpolate(u)
    ue, ge = mms.u(X), mms.grad(X)
    row["L2"] = float(np.sqrt((((U.value - ue) ** 2).sum(0) * bu.dx).sum()))
    row["H1"] = float(np.sqrt((((U.grad - ge) ** 2).sum((0, 1)) * bu.dx).sum()))
    row["L2_rel"] = row["L2"] / float(np.sqrt(((ue ** 2).sum(0) * bu.dx).sum()))
    row["H1_rel"] = row["H1"] / float(np.sqrt(((ge ** 2).sum((0, 1)) * bu.dx).sum()))
    _, J, _ = _kin(U.grad)
    ph = bp.interpolate(p).value if mixed else lam * (np.log(J) - mms.g(X))
    pe = mms.p(X)
    row["L2_p_rel"] = float(np.sqrt(((ph - pe) ** 2 * bu.dx).sum()) / np.sqrt((pe ** 2 * bu.dx).sum()))
    row["seconds"] = time.time() - t0
    return row


def mms_study(levels=(4, 8, 12), log=print):
    rows = []
    out = os.path.join(HERE, "mixed3d_mms.json")
    for nu in (0.4999, 0.3):
        E = 50.0
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        mms = Manufactured3D(mu, lam)
        for form in ("mixed", "displacement"):
            for n in levels:
                r = solve(n, nu, form, mms)
                rows.append(r)
                log(f"nu={nu} {form:12s} n={n:3d} dof={r['n_dof']:7d} steps={r['load_steps']} "
                    f"L2={r.get('L2_rel', float('nan')):.3e} H1={r.get('H1_rel', float('nan')):.3e} "
                    f"p={r.get('L2_p_rel', float('nan')):.3e} {r['seconds']:.1f} s")
                json.dump({"rows": rows, "amplitude": mms.amp}, open(out, "w"), indent=1, default=float)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "mms":
        mms_study()
