"""Mixed displacement-pressure formulation for nearly incompressible neo-Hookean material, 2D plane
strain (3 Dec 2026; reply of 30 Nov: "subsequently address near-incompressibility";
pre-registration mixed2d_preregistration.json, frozen before this solver was written).

Two-field perturbed Lagrangian:
    W(u, p) = mu/2 (tr C - 3 - 2 ln J) + p ln J - p^2 / (2 lam)        (plane strain, F_33 = 1)
Stationarity in p gives p = lam ln J, i.e. exactly the compressible material of pipeline2d_nh;
as lam -> infinity the constraint ln J = 0 is enforced without locking. Taylor-Hood elements:
P2 displacement, P1 continuous pressure (inf-sup stable). Residuals and tangent:
    R_u = int (mu (F - F^-T) + p F^-T) : grad v,       R_p = int (ln J - p / lam) q,
    K_uu = int grad du : [mu d_ik d_jl + (mu - p) Fit_il Fit_kj] : grad v,
    K_up = int q F^-T : grad v,   K_pu = int q F^-T : grad du,   K_pp = -int dp q / lam.
The displacement-only formulation (formulation="displacement") is the compressible P2 solver of
the pipeline with the same mesh, loads and Newton loop, for comparison.

    python -m omar_pfem.verification_agent.mixed2d mms
"""
import json
import os
import sys
import time

import numpy as np
import skfem as fem
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
SQUARE = {"name": "mixed_mms_square", "material": "neo_hookean", "E": 50.0, "nu": 0.4999, "plane": "strain",
          "domain": {"outer": [[0, 0], [10, 0], [10, 10], [0, 10]], "holes": []},
          "bcs": [{"segment": [[0, 0], [0, 10]], "type": "clamped"}], "points": {}}


def _kin(grad):
    F = grad + np.eye(2)[:, :, None, None]
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    Fit = np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J
    return F, J, Fit


class ManufacturedIncompressible:
    """u_e = curl psi, psi = A sin(kx x + 0.3) sin(ky y + 0.2) (divergence-free to first order),
    amplitude A for a peak Green-Lagrange strain of 5%. AMENDMENT (3 Dec, before any accuracy result
    at nu = 0.4999; see the pre-registration): the exact pressure is an independent bounded field
    p_e = 0.5 mu cos(kx x + 0.7) cos(ky y + 0.1), and the constraint gets the source
    g = ln J(u_e) - p_e / lam, so that (u_e, p_e) solves both formulations. Load fraction f:
    (f u_e, f p_e) is exact with the body force, traction and source evaluated at f."""

    def __init__(self, mu, lam, box=(0.0, 10.0, 0.0, 10.0), strain=0.05):
        x, y, a, s = sp.symbols("x y a s", real=True)
        x0, x1, y0, y1 = box
        kx, ky = 1.3 * sp.pi / (x1 - x0), 1.3 * sp.pi / (y1 - y0)
        psi = a * sp.sin(kx * x + sp.Rational(3, 10)) * sp.sin(ky * y + sp.Rational(1, 5))
        ux, uy = sp.diff(psi, y), -sp.diff(psi, x)
        F = sp.Matrix([[1 + sp.diff(ux, x), sp.diff(ux, y)], [sp.diff(uy, x), 1 + sp.diff(uy, y)]])
        J = F.det()
        Fit = F.inv().T
        p = s * sp.Rational(1, 2) * mu * sp.cos(kx * x + sp.Rational(7, 10)) * sp.cos(ky * y + sp.Rational(1, 10))
        Pm = mu * (F - Fit) + p * Fit
        bx = -(sp.diff(Pm[0, 0], x) + sp.diff(Pm[0, 1], y))
        by = -(sp.diff(Pm[1, 0], x) + sp.diff(Pm[1, 1], y))
        Egl = (F.T * F - sp.eye(2)) / 2
        emax = sp.sqrt((Egl[0, 0] - Egl[1, 1]) ** 2 / 4 + Egl[0, 1] ** 2) + (Egl[0, 0] + Egl[1, 1]) / 2
        lf = lambda e: sp.lambdify((x, y, a, s), e, "numpy")
        self._u = [lf(ux), lf(uy)]
        self._g = [[lf(sp.diff(ux, x)), lf(sp.diff(ux, y))], [lf(sp.diff(uy, x)), lf(sp.diff(uy, y))]]
        self._p, self._src = lf(p), lf(sp.log(J) - p / lam)
        self._P = [[lf(Pm[i, j]) for j in range(2)] for i in range(2)]
        self._b = [lf(bx), lf(by)]
        em = lf(emax)
        gg = np.linspace(0, 1, 121)
        Xg, Yg = np.meshgrid(x0 + gg * (x1 - x0), y0 + gg * (y1 - y0))
        lo, hi = 0.0, 0.5 * (x1 - x0)
        for _ in range(60):
            m = 0.5 * (lo + hi)
            lo, hi = (lo, m) if np.nanmax(np.abs(em(Xg, Yg, m, 0.0))) > strain else (m, hi)
        self.amp = 0.5 * (lo + hi)

    def _v(self, fn, x, y, frac):
        return np.asarray(fn(x, y, self.amp * frac, frac), float) * np.ones_like(np.asarray(x, float))

    def u(self, x, y, frac=1.0):
        return [self._v(f, x, y, frac) for f in self._u]

    def grad(self, x, y):
        return [[self._v(f, x, y, 1.0) for f in r] for r in self._g]

    def p(self, x, y, frac=1.0):
        return self._v(self._p, x, y, frac)

    def g(self, x, y, frac=1.0):
        return self._v(self._src, x, y, frac)

    def body(self, x, y, frac=1.0):
        return [self._v(f, x, y, frac) for f in self._b]

    def traction(self, x, y, nx, ny, frac=1.0):
        Pv = [[self._v(f, x, y, frac) for f in r] for r in self._P]
        return [Pv[0][0] * nx + Pv[0][1] * ny, Pv[1][0] * nx + Pv[1][1] * ny]


def solve(desc, n, formulation="mixed", mms=None):
    import pypardiso
    import scipy.sparse as spr
    from omar_pfem.verification_agent import geometry2d as G2
    t0 = time.time()
    prob = G2.make({k: v for k, v in desc.items() if k != "assumed"})
    msh, el = prob.build_mesh(n, None, "P2")
    E, nu = float(desc["E"]), float(desc["nu"])
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    io = 6
    bu = fem.Basis(msh, fem.ElementVector(el), intorder=io)
    mixed = formulation == "mixed"
    bp = fem.Basis(msh, fem.ElementTriP1(), intorder=io) if mixed else None
    X = bu.global_coordinates().value
    # supports: clamped segments of the description (exact displacement under MMS); every other
    # boundary facet gets the exact traction under MMS, the description's tractions otherwise
    mid = msh.p[:, msh.facets].mean(axis=1) / prob.a
    bf = msh.boundary_facets()
    used = np.zeros(bf.size, bool)
    D, neu = [], []
    for bc in desc["bcs"]:
        m = prob.facet_mask(mid, bf, bc) & ~used
        sel = bf[m]
        used |= m
        if sel.size == 0:
            continue
        if bc["type"] == "clamped":
            D.append(bu.get_dofs(facets=sel).all())
        elif mms is None and bc["type"] == "traction":
            tx, ty = bc["t"]
            neu.append((fem.FacetBasis(msh, bu.elem, intorder=io, facets=sel),
                        lambda fr, w, tx=tx, ty=ty: (fr * tx + 0 * w.x[0], fr * ty + 0 * w.x[0])))
    if mms is not None and (~used).any():
        neu.append((fem.FacetBasis(msh, bu.elem, intorder=io, facets=bf[~used]),
                    lambda fr, w: mms.traction(*w.x, *w.n, fr)))
    D = np.unique(np.concatenate(D)) if D else np.array([], int)
    # exact Dirichlet values (vector dofs: even = x, odd = y in the interleaved numbering of skfem)
    comp_of = np.zeros(bu.N, int)
    sp_idx = bu.split_indices()
    comp_of[sp_idx[1]] = 1

    def dirichlet_values(fr):
        if mms is None or D.size == 0:
            return np.zeros(D.size)
        dl = bu.doflocs[:, D]
        ue = mms.u(dl[0], dl[1], fr)
        return np.where(comp_of[D] == 0, ue[0], ue[1])

    @fem.LinearForm
    def r_u(v, w):
        F, J, Fit = _kin(w["U"].grad)
        p = w["P"] if mixed else lam * (np.log(J) - w["G"])
        return np.einsum("ij...,ij...->...", mu * (F - Fit) + p * Fit, v.grad)

    @fem.BilinearForm
    def k_uu(du, v, w):
        F, J, Fit = _kin(w["U"].grad)
        p = w["P"] if mixed else lam * (np.log(J) - w["G"])
        dF, gv = du.grad, v.grad
        out = (mu * np.einsum("ij...,ij...->...", dF, gv)
               + (mu - p) * np.einsum("il...,kj...,kl...,ij...->...", Fit, Fit, dF, gv))
        if not mixed:
            out = out + lam * np.einsum("ij...,ij...->...", Fit, gv) * np.einsum("kl...,kl...->...", Fit, dF)
        return out

    @fem.BilinearForm
    def k_up(dp, v, w):                               # trial p, test v
        _, _, Fit = _kin(w["U"].grad)
        return dp * np.einsum("ij...,ij...->...", Fit, v.grad)

    @fem.LinearForm
    def r_p(q, w):
        _, J, _ = _kin(w["U"].grad)
        return (np.log(J) - w["G"] - w["P"] / lam) * q

    @fem.BilinearForm
    def k_pp(dp, q, w):
        return -dp * q / lam

    def external(fr):
        f = np.zeros(bu.N)
        if mms is not None:
            b = mms.body(X[0], X[1], fr)
            f += fem.asm(fem.LinearForm(lambda v, w: b[0] * v.value[0] + b[1] * v.value[1]), bu)
        for fb, tf in neu:
            f += fem.asm(fem.LinearForm(lambda v, w, tf=tf: tf(fr, w)[0] * v.value[0] + tf(fr, w)[1] * v.value[1]), fb)
        return f

    Nu, Np = bu.N, (bp.N if mixed else 0)

    def attempt(nsteps):
        u, p = np.zeros(Nu), np.zeros(Np)
        hist = []
        for s in range(1, nsteps + 1):
            fr = s / nsteps
            u[D] = dirichlet_values(fr)
            fext = external(fr)
            r0 = None
            for it in range(31):
                U = bu.interpolate(u)
                if not np.all(_kin(U.grad)[1] > 0):
                    return None, None, hist + [[s, it, "J<=0"]]
                kw = {"U": U, "G": mms.g(X[0], X[1], fr) if mms is not None else 0 * X[0]}
                if mixed:
                    kw["P"] = bp.interpolate(p)
                Ru = fem.asm(r_u, bu, **kw) - fext
                Ru[D] = 0.0
                R = np.concatenate([Ru, fem.asm(r_p, bp, **kw)]) if mixed else Ru
                nr = float(np.linalg.norm(R))
                r0 = nr if r0 is None else r0
                if it > 0 and nr <= 1e-10 * max(r0, 1e-30):
                    break
                if it == 30:
                    return None, None, hist + [[s, it, "no convergence"]]
                Kuu = fem.asm(k_uu, bu, **kw)
                if mixed:
                    Kup = fem.asm(k_up, bp, bu, **kw)          # rows u, columns p
                    K = spr.bmat([[Kuu, Kup], [Kup.T, fem.asm(k_pp, bp, **kw)]]).tocsr()
                else:
                    K = Kuu
                free = np.setdiff1d(np.arange(Nu + Np), D)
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
           "n_elem": int(msh.t.shape[1])}
    v = msh.p[:, msh.t]
    area = 0.5 * np.abs((v[0, 1] - v[0, 0]) * (v[1, 2] - v[1, 0]) - (v[0, 2] - v[0, 0]) * (v[1, 1] - v[1, 0])).sum()
    row["h"] = float(np.sqrt(area / row["n_elem"]))
    if u is None:
        row.update(failed=True, newton=hist[-2:], seconds=time.time() - t0)
        return row
    U = bu.interpolate(u)
    if mms is not None:
        ue, ge = mms.u(X[0], X[1]), mms.grad(X[0], X[1])
        row["L2"] = float(np.sqrt((((U.value[0] - ue[0]) ** 2 + (U.value[1] - ue[1]) ** 2) * bu.dx).sum()))
        row["H1"] = float(np.sqrt((sum((U.grad[i, j] - ge[i][j]) ** 2 for i in range(2) for j in range(2)) * bu.dx).sum()))
        _, J, _ = _kin(U.grad)
        ph = bp.interpolate(p).value if mixed else lam * (np.log(J) - mms.g(X[0], X[1]))
        pe = mms.p(X[0], X[1])
        row["L2_p"] = float(np.sqrt(((ph - pe) ** 2 * bu.dx).sum()))
        row["L2_p_rel"] = row["L2_p"] / float(np.sqrt((pe ** 2 * bu.dx).sum()))
    row["seconds"] = time.time() - t0
    return row


def mms_study(levels=(4, 8, 16, 32), log=print):
    rows = []
    for nu in (0.4999, 0.3):
        desc = dict(SQUARE, nu=nu)
        E = desc["E"]
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        mms = ManufacturedIncompressible(mu, lam)
        for form in ("mixed", "displacement"):
            for n in levels:
                r = solve(desc, n, form, mms)
                rows.append(r)
                log(f"nu={nu} {form:12s} n={n:3d} dof={r['n_dof']:7d} L2={r.get('L2', float('nan')):.3e} "
                    f"H1={r.get('H1', float('nan')):.3e} p={r.get('L2_p_rel', float('nan')):.3e} {r['seconds']:.1f} s")
                json.dump({"rows": rows}, open(os.path.join(HERE, "mixed2d_mms.json"), "w"), indent=1, default=float)
    return rows


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "mms":
        mms_study()
