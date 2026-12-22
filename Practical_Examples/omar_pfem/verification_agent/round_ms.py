"""Round MS: manufactured solutions (MMS) as exact references for the FEM - neural operator comparison
(pre-registered in ms_preregistration.json before any data of this round; 21 Dec 2026).

Professor Rabczuk (21 Dec): "what about all the others which were added? Ideally, we should have a decent number of
adequate MMS solutions for FEM versus NO." Until now MMS verified the CODE once per formulation, and every FEM and
operator error on the platform was measured against a refined FEM reference. Here both are measured against an
EXACT solution, on the platform's own geometries, meshes, boundary-condition types and data format:

  * 12 base classes: the 8 hand-made classes A-H and 4 generated ones (X077, X085, X100, X105, the first four of
    round NG's random draw); geometry and material parameters of the base class, the load parameters dropped (the
    load is now defined by the manufactured field);
  * 2 families of manufactured displacement fields per base class (24 MMS classes):
      smooth - two trigonometric modes and a quadratic term with wave numbers k1, k2, phase, mix beta, scaled to a
               peak Green-Lagrange strain s (2-10%);
      steep  - a weaker smooth part (2-6%) plus a corner layer A_l S g(r) e_theta, g = (rho^2 + d^2)^(lam_c/2) - d^lam_c,
               at the class's rate-limiting corner (exponent lam_c of the linearized corner problem, as in the real
               singularity), regularised over a length d = 0.5-3% of the class size, peak strain 3-10%. It mimics
               the steep corner fields that limit the accuracy of the real problems, but stays bounded and
               admissible (J > 0 is checked);
  * body force -Div P and the exact nominal traction P N on every non-Dirichlet edge (tangential part on symmetry
    edges), exact displacement on clamped edges (normal component on symmetry edges): the boundary-condition types
    of the production problem, as in pipeline2d_nh's code verification;
  * FEM: the platform's P2 meshes (gpu_fem_assessment.level) and the same Newton/PARDISO iteration and checks as the
    reference solver (convergence, J > 0, load steps 4 -> 64), with the load fraction scaling the field;
  * data: 100 training and 20 test samples per MMS class, FEM at the base class's verified reference level; the
    coarse levels 2, 3, 4, 6, 8 on the test samples;
  * operators: deeponet and transolver_film (l2h1 loss, round-Z configurations, 400 epochs, seeds 0 and 1), trained
    on the reference-level FEM fields as on the platform;
  * errors against the exact field (quadrature on the isoparametric P2 mesh): relative L2, relative H1 seminorm,
    relative L2 of the first Piola-Kirchhoff stress; for the operators also against the reference FEM field.

    python -m omar_pfem.verification_agent.round_ms verify                 # solver check against pipeline2d_nh
    python -m omar_pfem.verification_agent.round_ms data <ms class|all> [--workers 8]
    python -m omar_pfem.verification_agent.round_ms gpu <task 1-6>
    python -m omar_pfem.verification_agent.round_ms compact | score
"""
import argparse
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ms_runs")
PREREG = os.path.join(HERE, "ms_preregistration.json")
BASES = ("A_nh_plate_hole", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole",
         "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole",
         "X077_generated", "X085_generated", "X100_generated", "X105_generated")
# amendment before data (21 Dec, 2nd freeze): the Mooney-Rivlin and Arruda-Boyce materials of round MA on two
# hand-made geometries with a re-entrant corner (L-bracket C, stepped plate G); the reference mesh of the base class
MATERIAL_BASES = (("C_nh_l_bracket", "mooney_rivlin"), ("C_nh_l_bracket", "arruda_boyce"),
                  ("G_nh_stepped_plate", "mooney_rivlin"), ("G_nh_stepped_plate", "arruda_boyce"))
MAT_TAG = {"neo_hookean": "", "mooney_rivlin": "mr", "arruda_boyce": "ab"}
LOAD_NAMES = ("tx", "ty", "F", "load")
FIELD = {"smooth": {"k1": (0.5, 2.0), "k2": (0.5, 2.0), "phase": (0.0, 3.1416), "beta": (-1.0, 1.0),
                    "strain": (0.02, 0.10)},
         "steep": {"k1": (0.5, 2.0), "k2": (0.5, 2.0), "phase": (0.0, 3.1416), "beta": (-1.0, 1.0),
                   "strain": (0.02, 0.06), "delta": (0.005, 0.03), "theta": (0.0, 6.2832),
                   "layer_strain": (0.03, 0.10)}}
FAMILIES = ("smooth", "steep")
LEVELS = (2, 3, 4, 6, 8)
N_TRAIN, N_TEST = 100, 20
STEPS = (4, 8, 16, 32, 64)
# 22 Dec 2026 (post hoc, after rounds MS/MS3): the load path from the undeformed state can end on a different
# discrete equilibrium (J > 0, relative error 0.6 against the exact field at the 3D reference level, up to 200 at
# coarse 2D levels), or fail half way, although the manufactured field is mild. Newton at the full load started
# from the interpolant of the exact field finds the equilibrium that approximates it; where both converge to the
# same equilibrium the results agree to 1e-15. The load path remains the fallback.
START = "exact"
ARCHS = ("deeponet", "transolver_film")
SEEDS = (0, 1)
CFG = {"deeponet": {"lr": 0.003, "wd": 0.0, "batch": 4, "width": 64, "depth": 6},
       "transolver_film": {"lr": 0.003, "wd": 1e-05, "batch": 1, "width": 64, "layers": 5, "slices": 32,
                           "mlp_ratio": 2}}
TASKS = 6


def ms_name(base, fam, material="neo_hookean"):
    return f"MS_{base.split('_')[0]}{MAT_TAG[material]}_{fam}"


def all_bases():
    return [(b, "neo_hookean") for b in BASES] + list(MATERIAL_BASES)


def ms_classes():
    return [ms_name(b, f, m) for b, m in all_bases() for f in FAMILIES]


# ------------------------------------------------------------------ class registry ------------------------
def _register():
    """MS classes in dataset_platform.CLASSES (geometry/material parameters of the base + field parameters), so
    that no_platform_models / no_zoo read their data like any platform class."""
    from omar_pfem.verification_agent import dataset_platform as P
    for base, material in all_bases():
        C = P.CLASSES[base]
        keep = [k for k in C["names"] if k not in LOAD_NAMES]
        load_mid = {k: float(np.mean(C["box"][k])) for k in C["names"] if k in LOAD_NAMES}
        for fam in FAMILIES:
            names = tuple(keep) + tuple(FIELD[fam])

            def desc(p, base=base, keep=tuple(keep), load_mid=load_mid, material=material):
                C_ = P.CLASSES[base]
                v = dict(zip(keep, list(p)[:len(keep)]), **load_mid)
                d = C_["description"]([v[k] for k in C_["names"]])
                return {**d, "material": material} if material != "neo_hookean" else d
            P.CLASSES[ms_name(base, fam, material)] = {
                "names": names, "box": {**{k: C["box"][k] for k in keep}, **FIELD[fam]}, "description": desc,
                "main": (keep[0], "strain"), "base": base, "family": fam, "n_geom": len(keep),
                "material": material, "text": f"manufactured {fam} field on the geometry of {base}, {material}"}


_register()


def info(cls):
    from omar_pfem.verification_agent import dataset_platform as P
    return P.CLASSES[cls]


def reference(base):
    """The base class's verified reference mesh (its pilot); class A (no_data.py): uniform level 16."""
    if base == "A_nh_plate_hole":
        return {"mesh": "uniform", "level": 16}
    return json.load(open(os.path.join(HERE, "no_runs", base, "pilot.json")))["reference"]


# ------------------------------------------------------------------ manufactured fields -------------------
_LAMB = {}


def _functions(material="neo_hookean"):
    """u, grad u and the body force -Div P of the neo-Hookean material (lambdified once, numpy). Arguments:
    x, y, A, k1, k2, ph, be, Al, d, th, cx, cy, lc, x0, y0, S, mu, lam."""
    if material in _LAMB:
        return _LAMB[material]
    import sympy as sp
    x, y, A, k1, k2, ph, be, Al, d, th, cx, cy, lc, x0, y0, S, mu, lam = sp.symbols(
        "x y A k1 k2 ph be Al d th cx cy lc x0 y0 S mu lam", real=True)
    xi, eta = (x - x0) / S, (y - y0) / S
    rho2 = ((x - cx) ** 2 + (y - cy) ** 2) / S ** 2
    g = (rho2 + d ** 2) ** (lc / 2) - d ** lc
    ux = A * S * (sp.sin(sp.pi * k1 * xi + ph) * sp.cos(sp.pi * k2 * eta + sp.Rational(1, 5)) + be * xi * eta) \
        + Al * S * g * sp.cos(th)
    uy = A * S * (sp.cos(sp.pi * k1 * xi + sp.Rational(1, 10)) * sp.sin(sp.pi * k2 * eta + ph)
                  + be * (xi ** 2 - eta ** 2) / 2) + Al * S * g * sp.sin(th)
    G = [[sp.diff(ux, x), sp.diff(ux, y)], [sp.diff(uy, x), sp.diff(uy, y)]]
    F = sp.Matrix([[1 + G[0][0], G[0][1]], [G[1][0], 1 + G[1][1]]])
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    Fit = sp.Matrix([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J
    Pm = mu * (F - Fit) + lam * sp.log(J) * Fit
    if material != "neo_hookean":                     # round MA's materials (materials2d, verified by MMS 20 Dec)
        from omar_pfem.verification_agent.materials2d import sympy_P
        Pm = sympy_P(material, F, mu, lam)
    bx = -(sp.diff(Pm[0, 0], x) + sp.diff(Pm[0, 1], y))
    by = -(sp.diff(Pm[1, 0], x) + sp.diff(Pm[1, 1], y))
    args = (x, y, A, k1, k2, ph, be, Al, d, th, cx, cy, lc, x0, y0, S, mu, lam)
    lf = lambda e: sp.lambdify(args, e, "numpy", cse=True)          # noqa: E731
    _LAMB[material] = {"u": [lf(ux), lf(uy)], "g": [[lf(G[i][j]) for j in range(2)] for i in range(2)],
                       "b": [lf(bx), lf(by)]}
    return _LAMB[material]


def nh_P(Gr, mu, lam, material="neo_hookean"):
    """First Piola-Kirchhoff stress of the plane-strain material from displacement gradients Gr (2, 2, ...)
    (neo-Hookean in closed form; Mooney-Rivlin / Arruda-Boyce from materials2d)."""
    F = Gr + np.eye(2).reshape((2, 2) + (1,) * (Gr.ndim - 2))
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    Fit = np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J
    with np.errstate(invalid="ignore", divide="ignore"):
        if material != "neo_hookean":
            from omar_pfem.verification_agent.materials2d import Material
            return Material(material, mu, lam).P(F), J
        return mu * (F - Fit) + lam * np.log(J) * Fit, J


class Field:
    """One manufactured sample: u*(x) = frac * (smooth + layer), with amplitudes fixed on the reference mesh."""

    def __init__(self, cls, p, prob, xq):
        C = info(cls)
        self.prob, self.mu, self.lam = prob, prob.mu, prob.lame
        self.mat = getattr(prob, "desc", {}).get("material", "neo_hookean")
        v = dict(zip(C["names"], p))
        from omar_pfem.verification_agent import no_platform_models as NPM
        ctx = NPM.Context(cls)
        self.x0, self.y0, self.S = float(ctx.x0[0]), float(ctx.x0[1]), float(ctx.scale_x)
        self.k1, self.k2, self.ph, self.be = v["k1"], v["k2"], v["phase"], v["beta"]
        self.d = v.get("delta", 0.01)
        self.th = v.get("theta", 0.0)
        self.cx, self.cy, self.lc = corner(prob)
        f = _functions(self.mat)
        self.f = f
        self.A = self._amp(xq, v["strain"], smooth=True)
        self.Al = self._amp(xq, v["layer_strain"], smooth=False) if "layer_strain" in v else 0.0
        Gr = self.grad(xq[0], xq[1])
        _, J = nh_P(Gr, self.mu, self.lam, self.mat)
        self.min_J = float(np.min(J))
        self.peak_strain = float(np.max(_strain(Gr)))

    def _args(self, x, y, A, Al):
        return (x, y, A, self.k1, self.k2, self.ph, self.be, Al, self.d, self.th, self.cx, self.cy, self.lc,
                self.x0, self.y0, self.S, self.mu, self.lam)

    def _grad(self, x, y, A, Al):
        a = self._args(x, y, A, Al)
        return np.array([[np.broadcast_to(self.f["g"][i][j](*a), np.shape(x)) for j in range(2)] for i in range(2)],
                        float)

    def _amp(self, xq, target, smooth):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            m = 0.5 * (lo + hi)
            Gr = self._grad(xq[0], xq[1], m if smooth else 0.0, 0.0 if smooth else m)
            lo, hi = (lo, m) if np.nanmax(_strain(Gr)) > target else (m, hi)
        return 0.5 * (lo + hi)

    # interface of pipeline2d_nh's manufactured solutions (frac = load fraction)
    def u(self, x, y, frac=1.0):
        a = self._args(x, y, self.A * frac, self.Al * frac)
        return [np.broadcast_to(self.f["u"][i](*a), np.shape(x)).astype(float) for i in range(2)]

    def grad(self, x, y, frac=1.0):
        return self._grad(x, y, self.A * frac, self.Al * frac)

    def body(self, x, y, frac=1.0):
        a = self._args(x, y, self.A * frac, self.Al * frac)
        return [np.broadcast_to(self.f["b"][i](*a), np.shape(x)).astype(float) for i in range(2)]

    def traction(self, x, y, nx, ny, frac=1.0):
        Pk, _ = nh_P(self.grad(x, y, frac), self.mu, self.lam, self.mat)
        return [Pk[0, 0] * nx + Pk[0, 1] * ny, Pk[1, 0] * nx + Pk[1, 1] * ny]

    def aux(self):
        return [self.A, self.Al, self.cx, self.cy, self.lc, self.min_J, self.peak_strain]


def _strain(Gr):
    """Largest principal Green-Lagrange strain."""
    F = Gr + np.eye(2).reshape((2, 2) + (1,) * (Gr.ndim - 2))
    E11 = 0.5 * (F[0, 0] ** 2 + F[1, 0] ** 2 - 1)
    E22 = 0.5 * (F[0, 1] ** 2 + F[1, 1] ** 2 - 1)
    E12 = 0.5 * (F[0, 0] * F[0, 1] + F[1, 0] * F[1, 1])
    return 0.5 * (E11 + E22) + np.sqrt(0.25 * (E11 - E22) ** 2 + E12 ** 2)


def corner(prob):
    """The rate-limiting corner with the smallest exponent; without one (class A), the top of the first circular
    hole with the exponent 2/3 (the layer then mimics a stress concentration, not a singularity)."""
    cs = [c for c in prob.corners if c["rate_limiting"]]
    if cs:
        c = min(cs, key=lambda c: min(c["rate_limiting"]))
        return float(c["x"] * prob.a), float(c["y"] * prob.a), float(min(min(c["rate_limiting"]), 0.99))
    h = next(h for h in prob.desc["domain"]["holes"] if "circle" in h)
    cx, cy, r = h["circle"]
    return float(cx), float(cy + r), 2.0 / 3.0


# ------------------------------------------------------------------ FEM with a manufactured load ----------
def boundary(prob, L):
    """Dirichlet DOFs with their component, and the Neumann facet sets with the traction components applied:
    the supports of gpu_fem_assessment.dirichlet_and_load, every other boundary facet loaded by the exact
    traction (symmetry edges: the tangential component)."""
    msh = L["msh"]
    mid = msh.p[:, msh.facets].mean(axis=1) / prob.a
    bf = msh.boundary_facets()
    used = np.zeros(bf.size, bool)
    neu = []
    for bc in prob.desc["bcs"]:
        seg = [[c / prob.a for c in q] for q in bc.get("segment", [[0, 0], [1, 0]])]
        m = prob.facet_mask(mid, bf, bc)
        sel = bf[m & ~used]
        used |= m
        if sel.size == 0:
            continue
        if bc["type"] == "symmetry":
            vertical = abs(seg[0][0] - seg[1][0]) < 1e-12
            neu.append((sel, (0.0, 1.0) if vertical else (1.0, 0.0)))
        elif bc["type"] != "clamped":
            neu.append((sel, (1.0, 1.0)))
    if (~used).any():
        neu.append((bf[~used], (1.0, 1.0)))
    return neu


def _facet_mapping(msh):
    """Fix of 22 Dec 2026 (post hoc, after the msdata run): skfem's isoparametric inverse mapping stops its
    Newton iteration at an absolute reference-coordinate step of 1e-12. On graded P2 meshes the corner elements
    are about 2e-4 wide at coordinates of order 10, so round-off alone gives steps of about 1e-10 and the
    iteration never terminates ("Newton iteration didn't converge up to TOL=1e-12"). This excluded every sample
    of MS_X077_* and MS_X105_*. Used only where the default fails (_facet_basis). Only the facet quadrature points are located with this mapping; 1e-9 in
    reference coordinates is far below any quadrature error. Affine meshes are unchanged."""
    if msh.affine:
        return None
    from skfem.mapping import MappingIsoparametric

    class _M(MappingIsoparametric):
        def invF(self, x, tind=None, newton_max_iters=50, newton_tol=1e-9):
            return super().invF(x, tind=tind, newton_max_iters=newton_max_iters, newton_tol=newton_tol)
    if not hasattr(msh, "_facet_map_tol"):
        msh._facet_map_tol = _M(msh, msh.elem(), msh.bndelem)
    return msh._facet_map_tol


def _facet_basis(msh, elem, sel):
    """skfem's default first (so every sample that worked before is unchanged), the mapping above only if the
    default inverse mapping does not terminate."""
    import skfem as fem
    try:
        return fem.FacetBasis(msh, elem, intorder=6, facets=sel)
    except Exception as e:                                   # noqa: BLE001
        if "Newton iteration didn't converge" not in str(e) or msh.affine:
            raise
        return fem.FacetBasis(msh, elem, intorder=6, facets=sel, mapping=_facet_mapping(msh))


def solve(prob, L, field, nsteps, start="zero"):
    """Newton (PARDISO) with the convergence and J > 0 checks of gpu_fem_assessment.solve_skfem_pardiso; the load
    fraction scales the manufactured field (body force, tractions, Dirichlet values)."""
    import pypardiso
    import skfem as fem
    from omar_pfem.verification_agent.pipeline2d_nh import _kin
    b, D, mu, lam = L["bv"], L["D"], prob.mu, prob.lame
    comp = np.zeros(b.N, int)
    comp[L["vmap"][:, 1]] = 1
    node_of = np.zeros(b.N, int)
    node_of[L["vmap"][:, 0]] = np.arange(len(L["nodes"]))
    node_of[L["vmap"][:, 1]] = np.arange(len(L["nodes"]))
    XD = L["nodes"][node_of[D]].T
    X = b.global_coordinates().value
    fbs = [(_facet_basis(L["msh"], b.elem, sel), cm) for sel, cm in boundary(prob, L)]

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

    mat = None
    if field.mat != "neo_hookean":                   # P and A once per Newton iteration, as the reference solver
        from omar_pfem.verification_agent.materials2d import material_of
        mat = material_of(prob)

        @fem.LinearForm
        def internal_q(v, w):
            return np.einsum("ij...,ij...->...", w["Pq"], v.grad)

        @fem.BilinearForm
        def tangent_q(du, v, w):
            return np.einsum("ijkl...,kl...,ij...->...", w["Aq"], du.grad, v.grad)

    def external(fr):
        bx, by = field.body(X[0], X[1], fr)
        f = fem.asm(fem.LinearForm(lambda v, w: bx * v.value[0] + by * v.value[1]), b)
        for fb, (cx_, cy_) in fbs:
            def lf(v, w, fr=fr, cx_=cx_, cy_=cy_):
                t = field.traction(w.x[0], w.x[1], w.n[0], w.n[1], fr)
                return cx_ * t[0] * v.value[0] + cy_ * t[1] * v.value[1]
            f += fem.asm(fem.LinearForm(lf), fb)
        return f
    t0 = time.perf_counter()
    u = np.zeros(b.N)
    if start == "exact":                   # 22 Dec (post hoc): Newton at the full load from the exact interpolant
        ue0 = field.u(b.doflocs[0], b.doflocs[1], 1.0)
        u = np.where(comp == 0, ue0[0], ue0[1]).astype(float)
        nsteps = 1
    for s in range(1, nsteps + 1):
        fr = s / nsteps
        ue = field.u(XD[0], XD[1], fr)
        target = np.where(comp[D] == 0, ue[0], ue[1])
        fext = external(fr)
        r0, last_du, conv = None, np.inf, False
        for it in range(31):
            # the Dirichlet increment enters through the first Newton update (setting it directly inverts the thin
            # boundary elements of fine meshes; found by the verification at level 32)
            xD = np.zeros(b.N)
            xD[D] = target - u[D]
            Uf = b.interpolate(u)
            Fq, Jq, _ = _kin(Uf.grad)
            if not np.all(Jq > 0):
                raise RuntimeError(f"J <= 0 in load step {s}/{nsteps}")
            R = (fem.asm(internal, b, U=Uf) if mat is None else fem.asm(internal_q, b, Pq=mat.P(Fq))) - fext
            R[D] = 0.0
            nr = float(np.linalg.norm(R))
            r0 = nr if r0 is None else r0
            if it > 0 and np.abs(xD[D]).max(initial=0) == 0 and (
                    nr <= 1e-10 * r0 or last_du <= 1e-12 * max(float(np.linalg.norm(u)), 1e-30)):
                conv = True
                break
            if it == 30 or not np.isfinite(nr):
                break
            K = fem.asm(tangent, b, U=Uf) if mat is None else fem.asm(tangent_q, b, Aq=mat.A(Fq))
            du = fem.solve(*fem.condense(K, -R, x=xD, D=D), solver=lambda A_, r_: pypardiso.spsolve(A_.tocsr(), r_))
            if start == "exact":           # backtracking: halve the update until J > 0 (at most 6 times)
                for _ in range(6):
                    if np.all(_kin(b.interpolate(u + du).grad)[1] > 0):
                        break
                    du = 0.5 * du
            u += du
            last_du = float(np.linalg.norm(du))
        if not conv:
            raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}")
    return u, time.perf_counter() - t0


def level(prob, n, mesh):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    return GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None, straight=straight and mesh == "graded")


def errors(nodes, elems, u_nodal, field, ref_nodal=None):
    """Relative L2, H1-seminorm and first-Piola-stress L2 errors of a nodal P2 field against the exact one
    (isoparametric quadrature, no_zoo.fe_ops); with ref_nodal also against that field (same mesh)."""
    from omar_pfem.verification_agent.no_zoo import fe_ops
    o = fe_ops(nodes, elems)
    xq = o["N"] @ nodes
    w = o["w"]
    ue = np.array(field.u(xq[:, 0], xq[:, 1]))
    ge = field.grad(xq[:, 0], xq[:, 1])
    Pe, _ = nh_P(ge, field.mu, field.lam, field.mat)

    def meas(f):
        uh = np.stack([o["N"] @ f[:, 0], o["N"] @ f[:, 1]])
        gh = np.array([[o["Gx"] @ f[:, i], o["Gy"] @ f[:, i]] for i in range(2)])
        Ph, J = nh_P(gh, field.mu, field.lam, field.mat)
        return uh, gh, Ph, J

    def rel(a, b_):
        sq = lambda z: (z.reshape(-1, z.shape[-1]) ** 2).sum(0)          # noqa: E731
        return float(np.sqrt((sq(a - b_) @ w) / (sq(b_) @ w)))
    uh, gh, Ph, J = meas(u_nodal)
    out = {"rel_L2": rel(uh, ue), "rel_H1": rel(gh, ge), "nonfinite": float(np.mean(~(J > 0)))}
    out["stress_L2"] = rel(Ph, Pe) if np.all(J > 0) else None
    if ref_nodal is not None:
        ur, gr, Pr, Jr = meas(ref_nodal)
        out.update({"vs_ref_rel_L2": rel(uh, ur), "vs_ref_rel_H1": rel(gh, gr),
                    "vs_ref_stress_L2": rel(Ph, Pr) if np.all(J > 0) else None})
    return out


def _one(args):
    """One sample: FEM at level n (mesh), the field fixed on the reference mesh. Returns arrays or an error."""
    import warnings
    warnings.filterwarnings("ignore")
    cls, p, n, mesh, ref = args[:5]
    aux = args[5] if len(args) > 5 else None
    from omar_pfem.verification_agent import geometry2d as G2
    try:
        prob = G2.make(info(cls)["description"](p))
        if aux is None:                    # amplitudes fixed on the reference mesh's quadrature points
            Lr = level(prob, ref["level"], ref["mesh"])
            field = Field(cls, p, prob, Lr["bv"].global_coordinates().value.reshape(2, -1))
            if field.min_J <= 0:
                return None, f"manufactured field not admissible (min J {field.min_J:.2e})"
        else:                              # coarse levels: the stored amplitudes of the test sample
            field = Field.__new__(Field)
            _restore(field, cls, p, prob, aux)
            field.min_J, field.peak_strain = float(aux[5]), float(aux[6])
            Lr = None
        L = Lr if (Lr is not None and (n, mesh) == (ref["level"], ref["mesh"])) else level(prob, n, mesh)
        err = None
        for st in ((("exact", 1),) if START == "exact" else ()) + tuple(("zero", k) for k in STEPS):
            start, st = st
            try:
                u, sec = solve(prob, L, field, st, start)
                un = u[L["vmap"]]
                return (L["nodes"], L["elements"].astype(np.int32), un, sec, st, field.aux(),
                        errors(L["nodes"], L["elements"], un, field)), None
            except RuntimeError as e:
                err = e
        return None, f"no convergence with {STEPS[-1]} load steps: {err}"
    except Exception as e:                                   # noqa: BLE001
        return None, f"{type(e).__name__}: {str(e)[:200]}"


# ------------------------------------------------------------------ data ----------------------------------
def data(cls, workers=8, n_train=N_TRAIN, n_test=N_TEST, levels=LEVELS, log=print):
    """test (seed 1) and train (seed 0) at the reference level; coarse levels on the test samples. Resumable."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    from omar_pfem.verification_agent import dataset_platform as P
    ref = reference(info(cls)["base"])
    d = os.path.join(HERE, "no_runs", cls)
    os.makedirs(d, exist_ok=True)
    os.makedirs(os.path.join(OUT, cls), exist_ok=True)
    man_f = os.path.join(OUT, cls, "manifest.json")
    man = json.load(open(man_f)) if os.path.exists(man_f) else {"class": cls, "reference": ref, "splits": {}}
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for split, n, seed in (("test", n_test, 1), ("train", n_train, 0)):
            f = os.path.join(d, f"{split}.npz")
            if split in man["splits"] and os.path.exists(f):
                log(f"{cls} {split}: reused")
                continue
            Ps = P.sample(cls, n, seed)
            arr, secs, steps, aux, errs, kept, failed = {}, [], [], [], [], [], []
            for j, (r, e) in enumerate(ex.map(_one, [(cls, p, ref["level"], ref["mesh"], ref) for p in Ps])):
                if r is None:
                    failed.append({"index": j, "params": Ps[j].tolist(), "error": e})
                    log(f"{cls} {split} {j} EXCLUDED: {e}")
                    continue
                i = len(kept)
                kept.append(j)
                arr[f"nodes_{i}"], arr[f"elements_{i}"], arr[f"u_{i}"] = r[0], r[1], r[2]
                secs.append(r[3])
                steps.append(r[4])
                aux.append(r[5])
                errs.append(r[6])
            np.savez_compressed(f, params=Ps[kept], seconds=np.array(secs), load_steps=np.array(steps),
                                level=ref["level"], mesh=ref["mesh"], aux=np.array(aux), **arr)
            man["splits"][split] = {"n": len(kept), "n_requested": n, "seed": seed, "excluded": failed,
                                    "cpu_seconds_total": float(sum(secs)), "reference_vs_exact": errs}
            json.dump(man, open(man_f, "w"), indent=1, default=float)
            log(f"{cls} {split}: {len(kept)}/{n}, {sum(secs):.0f} CPU s")
        # coarse FEM on the test samples (the same parameters)
        cf = os.path.join(OUT, cls, "fem_coarse.json")
        if not os.path.exists(cf):
            zt = np.load(os.path.join(d, "test.npz"))
            Ps, AX = zt["params"], zt["aux"]
            rows = []
            for n in levels:
                for j, (r, e) in enumerate(ex.map(_one, [(cls, p, n, ref["mesh"], ref, ax) for p, ax in zip(Ps, AX)])):
                    rows.append({"i": j, "n": n, **(r[6] if r is not None else {"failed": e}),
                                 **({"seconds": r[3], "n_dof": int(2 * len(r[0])), "load_steps": r[4]}
                                    if r is not None else {})})
                log(f"{cls} coarse level {n} done")
            json.dump({"class": cls, "rows": rows}, open(cf, "w"), indent=0, default=float)
    return man


# ------------------------------------------------------------------ operators -------------------------------
def final(arch, cls, seed, device="cuda", log=print, epochs=400):
    """Training on the reference-level FEM fields; predictions on the test set evaluated against the exact
    field and against the reference FEM."""
    from omar_pfem.verification_agent import no_zoo as Z
    path = os.path.join(OUT, cls, f"{arch}_seed{seed}.json")
    if os.path.exists(path):
        return json.load(open(path))
    D = Z.ClassData(cls, extra_tests=False)
    pred = os.path.join(OUT, cls, f"{arch}_seed{seed}_pred.npz")
    r = Z.train_eval(D, arch, CFG[arch], np.arange(len(D.samples["train"])), "test", range(len(D.samples["test"])),
                     epochs, seed, device, loss="l2h1", log=log, save_pred=pred)
    if not r.get("diverged"):
        from omar_pfem.verification_agent import geometry2d as G2
        z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
        P_ = np.load(pred)
        rows = []
        for i, s in enumerate(D.samples["test"]):
            prob = G2.make(info(cls)["description"](s["p"]))
            field = Field.__new__(Field)
            _restore(field, cls, s["p"], prob, z["aux"][i])
            rows.append({"i": i, **errors(s["x"], s["e"], P_[f"pred_{i}"], field, ref_nodal=s["u"])})
        r["exact_rows"] = rows
        r["exact_summary"] = {k: float(np.mean([x[k] for x in rows if x.get(k) is not None]))
                              for k in rows[0] if k != "i" and any(x.get(k) is not None for x in rows)}
        r["stress_finite_share"] = float(np.mean([x["stress_L2"] is not None for x in rows]))
    r |= {"arch": arch, "class": cls, "seed": seed, "cfg": CFG[arch]}
    json.dump(r, open(path, "w"), indent=0, default=float)
    log(f"MS FINAL {cls} {arch} seed {seed}: " + json.dumps(r.get("exact_summary", {}), default=float)[:200])
    return r


def _restore(field, cls, p, prob, aux):
    """A Field with the stored amplitudes (no new bisection)."""
    C = info(cls)
    v = dict(zip(C["names"], p))
    from omar_pfem.verification_agent import no_platform_models as NPM
    ctx = NPM.Context(cls)
    field.prob, field.mu, field.lam = prob, prob.mu, prob.lame
    field.mat = getattr(prob, "desc", {}).get("material", "neo_hookean")
    field.x0, field.y0, field.S = float(ctx.x0[0]), float(ctx.x0[1]), float(ctx.scale_x)
    field.k1, field.k2, field.ph, field.be = v["k1"], v["k2"], v["phase"], v["beta"]
    field.d, field.th = v.get("delta", 0.01), v.get("theta", 0.0)
    field.A, field.Al, field.cx, field.cy, field.lc = [float(a) for a in aux[:5]]
    field.f = _functions(field.mat)


def gpu(task, device="cuda", log=print):
    import traceback
    import torch
    log(f"MS task {task} on {os.uname()[1]}, {torch.cuda.get_device_name(0) if device.startswith('cuda') else 'cpu'}")
    for cls in json.load(open(PREREG))["classes"][task - 1::TASKS]:
        for s in SEEDS:
            for a in ARCHS:
                try:
                    final(a, cls, s, device, log)
                except Exception:                              # noqa: BLE001
                    log(f"FAILED final {a} {cls} {s}")
                    traceback.print_exc()


# ------------------------------------------------------------------ verification ---------------------------
def verify(log=print):
    """(1) This solver against pipeline2d_nh's own MMS solve (the production code-verification path) with the
    same manufactured field on the same mesh (levels 4, 8); (2) convergence rates of this solver against the exact
    field on uniform meshes, levels 4-32 (P2: L2 3, H1 2 for a smooth field)."""
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import dataset_platform as P
    out = {}
    # (1) the hand-made plate with a hole (curved boundary, symmetry + traction) and the stepped plate
    for cls in ("MS_A_smooth", "MS_G_steep"):
        C = info(cls)
        p = np.array([np.mean(C["box"][k]) for k in C["names"]])
        prob = G2.make(C["description"](p))
        rows = []
        for n in (4, 8, 16, 32):
            L = level(prob, n, "uniform")
            xq = L["bv"].global_coordinates().value.reshape(2, -1)
            Lr = level(prob, 32, "uniform")
            field = Field(cls, p, prob, Lr["bv"].global_coordinates().value.reshape(2, -1))
            u, _ = solve(prob, L, field, 4)
            e = errors(L["nodes"], L["elements"], u[L["vmap"]], field)
            row = {"n": n, "h": math.sqrt(prob.area() / L["elements"].shape[0]), **e}
            if n <= 8:                                         # (1) pipeline2d_nh with the same field and mesh
                ref = prob.solve(n, None, "P2", mms=field)
                Ue = np.array(field.u(xq[0], xq[1]))
                nrm = float(np.sqrt((Ue ** 2).sum(0) @ L["bv"].dx.reshape(-1)))
                row["pipeline2d_nh_abs_L2"] = ref.get("L2")
                Uf = L["bv"].interpolate(u)
                ab = float(np.sqrt(((Uf.value - Ue.reshape(Uf.value.shape)) ** 2).sum(0).reshape(-1) @ L["bv"].dx.reshape(-1)))
                row["this_abs_L2_skfem"] = ab
                row["rel_diff_to_pipeline2d_nh"] = abs(ab - ref["L2"]) / ref["L2"]
            rows.append(row)
            log(f"{cls} n={n}: " + json.dumps({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}))
        hs = np.array([r["h"] for r in rows])
        for k in ("rel_L2", "rel_H1"):
            e = np.array([r[k] for r in rows])
            row_rates = np.log(e[:-1] / e[1:]) / np.log(hs[:-1] / hs[1:])
            out.setdefault(cls, {})[f"rates_{k}"] = row_rates.tolist()
        out[cls]["rows"] = rows
        out[cls]["peak_strain"], out[cls]["min_J"] = field.peak_strain, field.min_J
    json.dump(out, open(os.path.join(HERE, "ms_verification.json"), "w"), indent=1, default=float)
    return out


# ------------------------------------------------------------------ scoring --------------------------------
def summary(cls):
    def op(a):
        R = [json.load(open(f)) for s in SEEDS
             for f in [os.path.join(OUT, cls, f"{a}_seed{s}.json")] if os.path.exists(f)]
        R = [r for r in R if "exact_summary" in r]
        if len(R) < len(SEEDS):
            return None
        return {k: float(np.mean([r["exact_summary"].get(k, np.nan) for r in R]))
                for k in ("rel_L2", "rel_H1", "stress_L2", "vs_ref_rel_L2", "vs_ref_rel_H1")} | {
            "stress_finite": float(np.mean([r["stress_finite_share"] for r in R]))}
    man_f, cf = os.path.join(OUT, cls, "manifest.json"), os.path.join(OUT, cls, "fem_coarse.json")
    if not (os.path.exists(man_f) and os.path.exists(cf)):
        return None
    man = json.load(open(man_f))
    refr = man["splits"]["test"]["reference_vs_exact"]
    rows = json.load(open(cf))["rows"]
    fem = {n: {k: float(np.mean([r[k] for r in rows if r["n"] == n and r.get(k) is not None]))
               for k in ("rel_L2", "rel_H1", "stress_L2")} for n in LEVELS}
    return {"reference": {k: float(np.mean([r[k] for r in refr if r.get(k) is not None]))
                          for k in ("rel_L2", "rel_H1", "stress_L2")},
            "fem": fem, "ops": {a: op(a) for a in ARCHS},
            "n_train": man["splits"]["train"]["n"], "n_test": man["splits"]["test"]["n"]}


def matched_level(S, a, q):
    e = S["ops"][a][q]
    return next((n for n in LEVELS if S["fem"][n][q] <= e), 99)


def score():
    pre = json.load(open(PREREG))
    Ssum = {c: summary(c) for c in pre["classes"]}
    use = [c for c, S in Ssum.items() if S and all(S["ops"].get(a) for a in ARCHS)]
    sm = [c for c in use if c.endswith("smooth")]
    st = [c for c in use if c.endswith("steep")]
    out = {"frozen": pre["frozen"], "usable": use, "hypotheses": {}, "per_class": Ssum}
    ok = len(use) >= pre["min_usable_classes"]

    def H(name, k, n, num, den, pred):
        res = (k * den >= num * n) if ok and n else None
        out["hypotheses"][name] = {"count": f"{k}/{n}", "threshold": f">= {num}/{den}", "predicted": pred,
                                   "verdict": "INCONCLUSIVE" if res is None else ("TRUE" if res else "FALSE")}
    H("MS1", sum(Ssum[c]["reference"]["rel_L2"] <= 1e-3 and Ssum[c]["reference"]["rel_H1"] <= 1e-2 for c in sm),
      len(sm), 1, 1, True)
    H("MS2", sum(Ssum[c]["ops"]["transolver_film"]["rel_L2"] <= 0.01 for c in sm), len(sm), 2, 3, True)
    H("MS3", sum(Ssum[c]["ops"]["transolver_film"]["rel_H1"] < Ssum[c]["ops"]["deeponet"]["rel_H1"] for c in use),
      len(use), 2, 3, True)
    pairs = [(c, c.replace("steep", "smooth")) for c in st if c.replace("steep", "smooth") in sm]
    H("MS4", sum(matched_level(Ssum[a], "transolver_film", "rel_H1") < matched_level(Ssum[b], "transolver_film", "rel_H1")
                 for a, b in pairs), len(pairs), 1, 2, True)
    cases = [(c, a, q) for c in use for a in ARCHS for q in ("L2", "H1")]
    H("MS5", sum(abs(Ssum[c]["ops"][a][f"vs_ref_rel_{q}"] - Ssum[c]["ops"][a][f"rel_{q}"]) <= 0.05 * Ssum[c]["ops"][a][f"rel_{q}"]
                 for c, a, q in cases), len(cases), 9, 10, True)
    json.dump(out, open(os.path.join(HERE, "ms_score.json"), "w"), indent=1, default=float)
    for k, v in out["hypotheses"].items():
        print(k, v["count"], v["threshold"], "->", v["verdict"], "(predicted TRUE)")
    return out


def compact():
    for c in json.load(open(PREREG))["classes"]:
        S = summary(c)
        if not S:
            print(c, "| incomplete")
            continue
        r = S["reference"]
        line = [c, f"ref {r['rel_L2']:.1e}/{r['rel_H1']:.1e}", "fem " + " ".join(
            f"L{n}:{S['fem'][n]['rel_L2']:.1e}/{S['fem'][n]['rel_H1']:.1e}" for n in LEVELS)]
        for a in ARCHS:
            o = S["ops"][a]
            line.append(f"{a[:4]} " + ("-" if not o else f"{o['rel_L2']:.1e}/{o['rel_H1']:.1e} vsref {o['vs_ref_rel_L2']:.1e}"))
        print(" | ".join(line))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("arg", nargs="?")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "verify":
        verify()
    elif a.cmd == "data":
        for c in (json.load(open(PREREG))["classes"] if a.arg == "all" else [a.arg]):
            try:
                data(c, a.workers)
            except Exception as ex:                            # noqa: BLE001
                print(f"FAILED data {c}: {type(ex).__name__}: {str(ex)[:200]}")
    elif a.cmd == "gpu":
        gpu(int(a.arg), a.device)
    elif a.cmd == "compact":
        compact()
    elif a.cmd == "score":
        score()
