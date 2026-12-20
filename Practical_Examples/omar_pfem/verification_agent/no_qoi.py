"""Full quantity-of-interest evaluation of neural operators and coarse FEM against the verified
references of the dataset platform (16 Dec 2026; programme of the reply of 5 Dec, point 2).

The earlier comparisons used the mean relative L2 displacement error and one point value per class.
This module measures, for every test sample, against the reference solution on its reference mesh:

  rel_L2         displacement, L2 norm
  rel_H1         displacement gradient, H1 seminorm
  energy         strain energy, relative error
  reaction       resultant reaction force on the supports (clamped / symmetry), relative error; any
                 FEM solution balances the applied dead load exactly, so for FEM it is zero and for a
                 neural operator it measures the violation of global equilibrium
  reaction_moment  moment of the nodal reactions about the centroid of the constrained DOF
                 locations (reference configuration); error divided by |R| times the half-extent of
                 the supports (the moment can be near zero, e.g. classes D and E, so a relative
                 error would be ill-conditioned; changed on 16 Dec after the coarse-FEM evaluation,
                 before any neural-operator training); not fixed by equilibrium at finite strain
  stress_L2      Cauchy stress (in-plane components and sigma_zz of plane strain), L2 norm
  local_u        largest pointwise displacement error / largest reference displacement
  local_vm       largest pointwise von Mises error / largest reference von Mises stress
  peak_vm        error of the largest von Mises stress / largest reference von Mises stress
  points         the point values of the class (u or v at a named node)

Pointwise (local, peak) measures are taken at the quadrature points (order 6) of the reference
mesh, outside disks of radius RHO * a around corners where the stress is singular (smallest
rate-limiting exponent below 1); the same measures including those disks are reported with the
suffix _all. The stress is unbounded at such corners, so its peak there is a property of the mesh
and not a quantity of interest.

Neural-operator predictions are nodal values on the reference mesh and are evaluated as the P2
interpolant on that mesh. A coarse FEM solution is evaluated directly: its values and gradients at
the reference quadrature points (gradients by central differences of the exact P2 field with step
1e-6 a, exact for quadratics), while its strain energy, reaction and point values are its own.

    python -m omar_pfem.verification_agent.no_qoi fem <class>          coarse FEM, all test samples
    python -m omar_pfem.verification_agent.no_qoi preds <class> <npz>  predictions of a neural operator
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = {"class_A": "A_nh_plate_hole"}   # run directory -> dataset_platform class (class A came first)
RHO = 0.025            # corner exclusion radius, fraction of the domain size a
DELTA = 1e-6           # finite-difference step, fraction of a
MEASURES = ("rel_L2", "rel_H1", "energy", "reaction", "reaction_moment", "stress_L2", "local_u", "local_vm", "peak_vm",
            "local_u_all", "local_vm_all", "peak_vm_all")


# ------------------------------------------------------------------ reference ---------------------
def reference(cls, split, i, Z=None):
    """Problem, reference level and reference solution of test (or train) sample i."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    if Z is None:
        Z = np.load(os.path.join(HERE, "no_runs", cls, f"{split}.npz"))
    p = Z["params"][i]
    prob = G2.make(P.CLASSES[KEY.get(cls, cls)]["description"](p))
    mesh, n = (str(Z["mesh"]) if "mesh" in Z else "uniform"), int(Z["level"])
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    lev = GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None,
                   straight=straight and mesh == "graded")
    nodes = Z[f"nodes_{i}"]
    if lev["nodes"].shape != nodes.shape or np.abs(lev["nodes"] - nodes).max() > 1e-9 * prob.a:
        raise RuntimeError(f"{cls} {split} {i}: rebuilt reference mesh differs from the stored one")
    U = np.zeros(lev["bv"].N)
    U[lev["vmap"]] = Z[f"u_{i}"]
    return prob, lev, U, p


def nodal_to_dofs(lev, u_nodal):
    U = np.zeros(lev["bv"].N)
    U[lev["vmap"]] = u_nodal
    return U


# ------------------------------------------------------------------ mechanics ---------------------
def cauchy(prob, G):
    """Cauchy stress (s11, s22, s12, s33) and von Mises from displacement gradients G (2, 2, ...)."""
    mu, lam = prob.mu, prob.lame
    F = G + np.eye(2).reshape((2, 2) + (1,) * (G.ndim - 2))
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":            # 20 Dec: MR/AB (materials2d)
        from omar_pfem.verification_agent.materials2d import material_of
        with np.errstate(all="ignore"):
            Fs = np.where(J > 0, F, np.nan)
            s, s33 = material_of(prob).cauchy(Fs)
        vm = np.sqrt(0.5 * ((s[0, 0] - s[1, 1]) ** 2 + (s[1, 1] - s33) ** 2 + (s33 - s[0, 0]) ** 2) + 3 * s[0, 1] ** 2)
        return np.array([s[0, 0], s[1, 1], s[0, 1], s33]), vm
    B = np.einsum("ik...,jk...->ij...", F, F)
    lnJ = np.log(np.where(J > 0, J, np.nan))
    s11 = (mu * (B[0, 0] - 1) + lam * lnJ) / J
    s22 = (mu * (B[1, 1] - 1) + lam * lnJ) / J
    s12 = mu * B[0, 1] / J
    s33 = lam * lnJ / J                                  # plane strain, F33 = 1
    vm = np.sqrt(0.5 * ((s11 - s22) ** 2 + (s22 - s33) ** 2 + (s33 - s11) ** 2) + 3 * s12 ** 2)
    return np.array([s11, s22, s12, s33]), vm


def energy(prob, G, dx):
    mu, lam = prob.mu, prob.lame
    F = G + np.eye(2).reshape((2, 2) + (1,) * (G.ndim - 2))
    J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":            # 20 Dec: MR/AB (materials2d)
        from omar_pfem.verification_agent.materials2d import material_of
        return float((material_of(prob).W(F) * dx).sum())
    trC = (F ** 2).sum((0, 1))
    W = mu / 2 * (trC + 1 - 3 - 2 * np.log(J)) + lam / 2 * np.log(J) ** 2
    return float((W * dx).sum())


def reaction(prob, lev, U):
    """Resultant of the internal nodal forces at the constrained DOFs, per component."""
    import skfem as fem
    from omar_pfem.verification_agent.pipeline2d_nh import _kin
    b, mu, lam = lev["bv"], prob.mu, prob.lame

    @fem.LinearForm
    def internal(v, w):
        F, J, Fit = _kin(w["U"].grad)
        return np.einsum("ij...,ij...->...", mu * (F - Fit) + lam * np.log(J) * Fit, v.grad)
    if getattr(prob, "material", "neo_hookean") != "neo_hookean":            # 20 Dec: MR/AB (materials2d)
        from omar_pfem.verification_agent.materials2d import material_of
        mat = material_of(prob)

        @fem.LinearForm
        def internal_q(v, w):
            return np.einsum("ij...,ij...->...", w["Pq"], v.grad)
        f = internal_q.assemble(b, Pq=mat.P(_kin(b.interpolate(U).grad)[0]))
    else:
        f = internal.assemble(b, U=b.interpolate(U))
    comp = np.zeros(b.N, int)
    comp[lev["vmap"][:, 1]] = 1
    D = np.asarray(lev["D"]).ravel()
    R = np.array([f[D[comp[D] == c]].sum() for c in (0, 1)])
    X = b.doflocs[:, D]
    xc = X.mean(1)                     # moment about the centroid of the constrained DOF locations
    arm = np.where(comp[D] == 1, X[0] - xc[0], -(X[1] - xc[1]))
    ell = float(np.hypot(X[0] - xc[0], X[1] - xc[1]).max())     # half-extent of the supports
    return R, float((arm * f[D]).sum()), ell


def corner_mask(prob, X):
    """True at points outside the exclusion disks of the stress-singular corners."""
    keep = np.ones(X.shape[1:], bool)
    for c in prob.corners:
        if min(c["rate_limiting"]) < 1.0:
            cx, cy = c["x"] * prob.a, c["y"] * prob.a
            keep &= np.hypot(X[0] - cx, X[1] - cy) > RHO * prob.a
    return keep


# ------------------------------------------------------------------ fields ------------------------
class RefFields:
    """Everything of the reference solution at the reference quadrature points."""

    def __init__(self, prob, lev, U):
        b = lev["bv"]
        self.prob, self.lev, self.U = prob, lev, U
        Uf = b.interpolate(U)
        self.dx = b.dx
        self.X = b.global_coordinates().value
        self.u, self.G = Uf.value, Uf.grad
        self.sig, self.vm = cauchy(prob, self.G)
        self.W = energy(prob, self.G, self.dx)
        self.R, self.M, self.ell = reaction(prob, lev, U)
        self.pts = prob.point_values(U, b, lev["msh"])
        self.keep = corner_mask(prob, self.X)


def _rel(a, b):
    return float(abs(a - b) / abs(b)) if b != 0 else float("nan")


def compare(ref, u, G, W, RM, pts):
    """Error measures of a field (values u, gradients G at the reference quadrature points) and its
    own energy W, reaction R and point values pts against the reference."""
    dx, k = ref.dx, ref.keep
    sig, vm = cauchy(ref.prob, G)
    R, M = RM[0], RM[1]
    du2 = ((u - ref.u) ** 2).sum(0)
    out = {
        "rel_L2": float(np.sqrt((du2 * dx).sum() / ((ref.u ** 2).sum(0) * dx).sum())),
        "rel_H1": float(np.sqrt((((G - ref.G) ** 2).sum((0, 1)) * dx).sum() / (((ref.G ** 2).sum((0, 1))) * dx).sum())),
        "energy": _rel(W, ref.W),
        "reaction": float(np.linalg.norm(R - ref.R) / np.linalg.norm(ref.R)),
        "reaction_moment": float(abs(M - ref.M) / (np.linalg.norm(ref.R) * ref.ell)),
        "stress_L2": float(np.sqrt(np.nansum(((sig - ref.sig) ** 2).sum(0) * dx) / (((ref.sig ** 2).sum(0)) * dx).sum())),
    }
    umax = np.sqrt((ref.u ** 2).sum(0))
    dvm = np.abs(vm - ref.vm)
    for suf, m in (("", k), ("_all", np.ones_like(k))):
        out["local_u" + suf] = float(np.sqrt(du2[m]).max() / umax[m].max())
        out["local_vm" + suf] = float(np.nanmax(dvm[m]) / ref.vm[m].max())
        out["peak_vm" + suf] = float(abs(np.nanmax(vm[m]) - ref.vm[m].max()) / ref.vm[m].max())
    out["nonfinite_stress_fraction"] = float(np.mean(~np.isfinite(vm)))
    for name, val in ref.pts.items():
        out[name] = _rel(pts[name], val)
    return out


class StoredRef:
    """The reference fields from the STORED mesh and solution only (no re-meshing): the fallback when the
    rebuilt reference mesh differs from the stored one (another gmsh version, e.g. on the cluster).
    Same quantities as RefFields; checked against it on the local machine (16 Dec)."""

    def __init__(self, cls, split, i, Z=None):
        from omar_pfem.verification_agent import dataset_platform as P
        from omar_pfem.verification_agent import geometry2d as G2
        from omar_pfem.verification_agent.no_zoo import fe_ops
        if Z is None:
            Z = np.load(os.path.join(HERE, "no_runs", cls, f"{split}.npz"))
        self.prob = G2.make(P.CLASSES[KEY.get(cls, cls)]["description"](Z["params"][i]))
        self.nodes, self.elems = Z[f"nodes_{i}"], Z[f"elements_{i}"]
        self.ops = fe_ops(self.nodes, self.elems)
        self.dx = self.ops["w"]
        self.X = np.stack([self.ops["N"] @ self.nodes[:, 0], self.ops["N"] @ self.nodes[:, 1]])
        a = self.prob.a
        tol = 1e-6 * a
        fixed = np.zeros((len(self.nodes), 2), bool)
        for bc in self.prob.desc["bcs"]:
            if bc["type"] not in ("clamped", "symmetry"):
                continue
            A, B = (np.asarray(q, float) for q in bc["segment"])
            d = B - A
            tt = np.clip(((self.nodes - A) @ d) / (d @ d), 0, 1)
            on = np.hypot(*(self.nodes - A - tt[:, None] * d).T) < tol
            if bc["type"] == "clamped":
                fixed[on] = True
            else:                                        # symmetry: the normal component is fixed
                fixed[on, 0 if abs(d[0]) < abs(d[1]) else 1] = True
        self.fixed = fixed
        self.keep = corner_mask(self.prob, self.X)
        u = Z[f"u_{i}"]
        self.u, self.G = self.fields(u)
        self.sig, self.vm = cauchy(self.prob, self.G)
        self.W = energy(self.prob, self.G, self.dx)
        (self.R, self.M, self.ell) = self.reaction(u)
        self.pts = self.points(u)

    def fields(self, u):
        o = self.ops
        val = np.stack([o["N"] @ u[:, 0], o["N"] @ u[:, 1]])
        G = np.array([[o["Gx"] @ u[:, c], o["Gy"] @ u[:, c]] for c in (0, 1)])
        return val, G

    def reaction(self, u):
        mu, lam = self.prob.mu, self.prob.lame
        _, G = self.fields(u)
        F = G + np.eye(2)[:, :, None]
        J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
        Fit = np.array([[F[1, 1], -F[1, 0]], [-F[0, 1], F[0, 0]]]) / J
        P = mu * (F - Fit) + lam * np.log(J) * Fit
        if getattr(self.prob, "material", "neo_hookean") != "neo_hookean":   # 20 Dec: MR/AB (materials2d)
            from omar_pfem.verification_agent.materials2d import material_of
            P = material_of(self.prob).P(F)
        o, w = self.ops, self.dx
        f = np.stack([o["Gx"].T @ (w * P[c, 0]) + o["Gy"].T @ (w * P[c, 1]) for c in (0, 1)], 1)   # (Nn, 2)
        D = np.argwhere(self.fixed)
        xs = self.nodes[D[:, 0]]
        xc = xs.mean(0)
        R = np.array([f[D[D[:, 1] == c, 0], c].sum() for c in (0, 1)])
        arm = np.where(D[:, 1] == 1, xs[:, 0] - xc[0], -(xs[:, 1] - xc[1]))
        return R, float((arm * f[D[:, 0], D[:, 1]]).sum()), float(np.hypot(*(xs - xc).T).max())

    def points(self, u):
        out = {}
        for name, (px, py, comp) in self.prob.desc.get("points", {}).items():
            j = int(np.argmin(np.hypot(self.nodes[:, 0] - px, self.nodes[:, 1] - py)))
            out[name] = float(u[j, 0 if comp == "x" else 1])
        return out

    def evaluate(self, u_nodal):
        val, G = self.fields(u_nodal)
        return compare(self, val, G, energy(self.prob, G, self.dx), self.reaction(u_nodal), self.points(u_nodal))


def evaluate_nodal(ref, u_nodal):
    """A neural-operator prediction: nodal values on the reference mesh, P2 interpolant there."""
    lev, prob = ref.lev, ref.prob
    U = nodal_to_dofs(lev, u_nodal)
    Uf = lev["bv"].interpolate(U)
    return compare(ref, Uf.value, Uf.grad, energy(prob, Uf.grad, ref.dx), reaction(prob, lev, U),
                   prob.point_values(U, lev["bv"], lev["msh"]))


def evaluate_fem(ref, prob, lev_c, Uc):
    """A coarse FEM solution: exact values and gradients at the reference quadrature points, its own
    energy, reaction and point values."""
    from omar_pfem.verification_agent import kinn as K
    b = lev_c["bv"]
    X = ref.X.reshape(2, -1).T
    d = DELTA * prob.a
    val = K._probe_vec(b, Uc, X).T
    G = np.zeros((2, 2, X.shape[0]))
    for j in range(2):
        e = np.zeros(2)
        e[j] = d
        G[:, j] = (K._probe_vec(b, Uc, X + e) - K._probe_vec(b, Uc, X - e)).T / (2 * d)
    shp = ref.X.shape[1:]
    Ucf = b.interpolate(Uc)
    return compare(ref, val.reshape((2,) + shp), G.reshape((2, 2) + shp), energy(prob, Ucf.grad, b.dx),
                   reaction(prob, lev_c, Uc), prob.point_values(Uc, b, lev_c["msh"]))


# ------------------------------------------------------------------ drivers -----------------------
def fem(cls, levels=(2, 3, 4, 6, 8), log=print):
    """All coarse FEM levels on all test samples of a class."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    mesh = str(Z["mesh"]) if "mesh" in Z else "uniform"
    rows = []
    for i in range(len(Z["params"])):
        prob, lev, U, p = reference(cls, "test", i, Z)
        ref = RefFields(prob, lev, U)
        for n in levels:
            straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
            lc = GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None,
                          straight=straight and mesh == "graded")
            uc = None
            for steps in P.STEPS:
                try:
                    uc, _ = GA.solve_skfem_pardiso(prob, lc, nsteps=steps)
                    if np.all(np.isfinite(uc)):
                        break
                except Exception:                     # noqa: PERF203
                    uc = None
            if uc is None or not np.all(np.isfinite(uc)):
                rows.append({"i": i, "n": n, "failed": True})
                continue
            rows.append({"i": i, "n": n, "n_dof": int(lc["n_dof"])} | evaluate_fem(ref, prob, lc, uc))
        log(f"{cls} test {i}: " + ", ".join(f"n={r['n']} H1 {r.get('rel_H1', float('nan')):.2e}"
                                             for r in rows[-len(levels):]))
    path = os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")
    json.dump({"class": cls, "rho": RHO, "rows": rows}, open(path, "w"), indent=0)
    return rows


def predictions(cls, npz, log=print):
    """Predictions of one neural operator (npz with pred_<i> nodal arrays on the test meshes)."""
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    Pz = np.load(npz)
    rows = []
    for i in range(len(Z["params"])):
        try:
            prob, lev, U, p = reference(cls, "test", i, Z)
            rows.append({"i": i} | evaluate_nodal(RefFields(prob, lev, U), Pz[f"pred_{i}"]))
        except RuntimeError:                          # rebuilt mesh differs: stored-mesh path
            rows.append({"i": i, "stored_mesh_path": True} | StoredRef(cls, "test", i, Z).evaluate(Pz[f"pred_{i}"]))
    return rows


def summary(rows, keys=None):
    keys = keys or [k for k in rows[0] if k not in ("i", "n", "n_dof", "failed", "nonfinite_stress_fraction",
                                                    "stored_mesh_path")]
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows if k in r], float)
        out[k] = {"mean": float(np.nanmean(v)), "median": float(np.nanmedian(v)),
                  "p95": float(np.nanpercentile(v, 95)), "max": float(np.nanmax(v))}
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cls")
    ap.add_argument("npz", nargs="?")
    a = ap.parse_args()
    if a.cmd == "fem":
        fem(a.cls)
    elif a.cmd == "preds":
        rows = predictions(a.cls, a.npz)
        json.dump({"rows": rows, "summary": summary(rows)}, sys.stdout, indent=1)
