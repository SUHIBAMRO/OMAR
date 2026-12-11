"""Mixed displacement-pressure reference for the B3 bushing (11 Dec 2026).

Professor Rabczuk, reply of 11 Dec 2026, point (c): the full-tensor discrepancy at the groove shoulders is
dominated by unresolved pressure; try a mixed displacement-pressure reference and check its convergence.
Pre-registration: revision_results/mixed_up_preregistration.json (frozen before the cluster run).

Formulation (the B3 energy exactly: psi = mu/2 (tr C - 3 - 2 ln J) + lam/2 (ln J)^2, written in mixed form)
    W(u, p) = mu/2 (tr C - 3 - 2 ln J) + p ln J - p^2 / (2 lam),
stationary in p at p = lam ln J. Taylor-Hood P2/P1 tetrahedra (the element of omar_pfem.verification_agent.mixed3d,
verified there by manufactured solutions in 3D), on the bushing's structured hexahedral grid
(data_generate_B3.generate_grid_hex8_bushing, the generator of every B3 mesh) with every hexahedron split into six
tetrahedra along its main diagonal; material per hexahedron = mean of E and nu over its 8 nodes (as solve_one_sample),
the sample's E and nu interpolated from the production grid exactly as for every finer B3 reference.
Boundary conditions as solve_one_sample: core surface (r = R_in(z)) bonded, prescribed rigid rotation phi about the
y-axis through (0, 0, Lz/2); housing (r = R_out) fixed; mirror plane y = 0: u_y = 0; end faces free. Load: phi in
equal increments (10, halved on failure), Newton on the coupled (u, p) system, MKL PARDISO.

Evaluation: at the common points of revision_shoulder_check (same spheres, same grid, same weights), the Cauchy
stress sigma = (mu (F - F^-T) + p F^-T) F^T / J with the mixed pressure field p; the existing references
(950,400 linear, Q20) and the operator are evaluated at the same points with revision_shoulder_check's own routines.

    python -m omar_pfem.revision_mixed_up --run_dir /scratch/gole3157/pfem_run --out_dir OUT
"""
import argparse
import json
import os
import time

import numpy as np
import scipy.sparse as spr
import skfem as fem

from omar_pfem.data.data_generate_B3 import (generate_grid_hex8_bushing, boundary_node_sets, rigid_rotation_displacement)
from omar_pfem.data.data_generate_B3_dataset import GROOVE_DEPTH, GROOVE_HALF_WIDTH, R_GRADING, DEFAULT_RESOLUTION
from omar_pfem.data.mesh_convergence_B3 import R_IN0, R_OUT, LZ

SPLIT = np.array([(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)])


def _kin(grad):
    F = grad + np.eye(3)[:, :, None, None]
    c = np.empty_like(F)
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
    return F, J, c / J


def bushing_tet_mesh(res):
    """Structured bushing grid -> tetrahedra (6 per hexahedron, main-diagonal split, conforming because every
    hexahedron has the same local orientation), positive orientation enforced. Returns mesh, parent hex index,
    hex connectivity and the vertex coordinates (identical to the hexahedral grid's nodes)."""
    nodes, hexes = generate_grid_hex8_bushing(R_IN0, R_OUT, LZ, *res, GROOVE_DEPTH, GROOVE_HALF_WIDTH,
                                              r_grading=R_GRADING)
    t = hexes[:, SPLIT].reshape(-1, 4)
    parent = np.repeat(np.arange(len(hexes)), 6)
    p = nodes[t]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    neg = vol < 0
    t[neg, 1], t[neg, 2] = t[neg, 2].copy(), t[neg, 1].copy()
    assert np.all(np.abs(vol) > 0), "degenerate tetrahedron"
    msh = fem.MeshTet(nodes.T.copy(), t.T.copy())
    return msh, parent, hexes, nodes


def material_fields(E_c, nu_c, res):
    """Production-grid nodal E, nu -> this grid's nodes (the interpolation of every finer B3 reference)."""
    from omar_pfem.evaluate_B3_qois_finer import interpolate_node_field_to_finer_mesh
    E = interpolate_node_field_to_finer_mesh(E_c, *DEFAULT_RESOLUTION, *res, R_GRADING)
    nu = interpolate_node_field_to_finer_mesh(nu_c, *DEFAULT_RESOLUTION, *res, R_GRADING)
    return np.asarray(E).reshape(-1), np.asarray(nu).reshape(-1)


class FastAssembler:
    """Vectorised assembly of the mixed residual and tangent (the same forms as solve_mixed's skfem forms, all
    elements at once with torch, straight-sided P2/P1 tetrahedra) on the FREE degrees of freedom, with a sparsity
    pattern and scatter map built once. Verified against the skfem forms (see the tests in the revision log)."""

    def __init__(self, msh, bu, bp, MUe, LAMe, free, Nu, Np, threads=None):
        import torch
        self.torch = torch
        if threads:
            torch.set_num_threads(threads)
        dt = torch.float64
        P = msh.p.T
        T = msh.t.T
        p0 = P[T[:, 0]]
        Jm = np.stack([P[T[:, 1]] - p0, P[T[:, 2]] - p0, P[T[:, 3]] - p0], axis=2)
        Jinv = np.linalg.inv(Jm)
        detJ = np.abs(np.linalg.det(Jm))
        Xq, Wq = bu.X, bu.W
        sc = bu.elem.elem
        dN = np.stack([sc.lbasis(Xq, a)[1] for a in range(10)], axis=0)        # (10, 3, nq)
        Np_ = np.stack([bp.elem.lbasis(Xq, c)[0] for c in range(4)], axis=0)   # (4, nq)
        self.G = torch.tensor(np.einsum("ajq,ejk->eqak", dN, Jinv), dtype=dt)  # (ne, nq, 10, 3)
        self.dx = torch.tensor(detJ[:, None] * Wq[None, :], dtype=dt)          # (ne, nq)
        self.Np = torch.tensor(Np_.T, dtype=dt)                                # (nq, 4)
        self.mu = torch.tensor(MUe, dtype=dt)[:, None]                         # (ne, 1)
        self.lam = torch.tensor(LAMe, dtype=dt)[:, None]
        ed = bu.element_dofs                                                   # (30, ne): row 3a+i
        self.eu = torch.tensor(ed.T.reshape(-1, 10, 3), dtype=torch.long)      # (ne, 10, 3)
        self.ep = torch.tensor(bp.element_dofs.T, dtype=torch.long)            # (ne, 4)
        ne = ed.shape[1]
        gidx = np.full(Nu + Np, -1, dtype=np.int64)
        gidx[free] = np.arange(free.size)
        self.nfree = free.size
        rows_u = ed.T                                                          # (ne, 30) global u dofs
        rows_p = bp.element_dofs.T + Nu                                        # (ne, 4) global p dofs
        allr = np.concatenate([rows_u, rows_p], axis=1)                        # (ne, 34)
        R = np.repeat(allr[:, :, None], 34, axis=2)
        C = np.repeat(allr[:, None, :], 34, axis=1)
        fr, fc = gidx[R].reshape(-1), gidx[C].reshape(-1)
        keep = (fr >= 0) & (fc >= 0)
        self.keep = torch.tensor(keep)
        key = fr[keep] * self.nfree + fc[keep]
        ukey, inv = np.unique(key, return_inverse=True)
        ur = ukey // self.nfree
        indptr = np.zeros(self.nfree + 1, dtype=np.int64)
        np.add.at(indptr, ur + 1, 1)
        self.indptr = np.cumsum(indptr)
        self.indices = (ukey % self.nfree).astype(np.int32)
        self.inv = torch.tensor(inv, dtype=torch.long)
        self.nnz = ukey.size
        rf = gidx[allr].reshape(-1)
        self.rkeep = torch.tensor(rf >= 0)
        self.rpos = torch.tensor(rf[rf >= 0], dtype=torch.long)
        self.ne = ne

    def assemble(self, u, p, need_K=True):
        torch = self.torch
        ut = torch.as_tensor(u)
        pt = torch.as_tensor(p)
        ue = ut[self.eu]                                                       # (ne, 10, 3)
        pe = pt[self.ep]                                                       # (ne, 4)
        H = torch.einsum("eai,eqak->eqik", ue, self.G)
        F = H + torch.eye(3, dtype=H.dtype)
        J = torch.linalg.det(F)
        if not bool((J > 0).all()):
            return None
        Fit = torch.linalg.inv(F).transpose(-1, -2)
        Pq = pe @ self.Np.T                                                    # (ne, nq)
        PK = self.mu[..., None, None] * (F - Fit) + Pq[..., None, None] * Fit
        ru = torch.einsum("eq,eqij,eqaj->eai", self.dx, PK, self.G).reshape(self.ne, 30)
        rp = torch.einsum("eq,eqc->ec", self.dx * (torch.log(J) - Pq / self.lam), self.Np.expand(self.ne, -1, -1))
        rel = torch.cat([ru, rp], dim=1).reshape(-1)
        R = torch.zeros(self.nfree, dtype=rel.dtype).index_add_(0, self.rpos, rel[self.rkeep])
        if not need_K:
            return R.numpy(), None
        FG = torch.einsum("eqij,eqaj->eqai", Fit, self.G)                     # (Fit G_a)_i
        GG = torch.einsum("eqaj,eqbj->eqab", self.G, self.G)
        w1 = self.dx * self.mu                                                 # (ne, nq)
        w2 = self.dx * (self.mu - Pq)
        Kuu = (torch.einsum("eq,eqab->eab", w1, GG)[:, :, None, :, None] * torch.eye(3, dtype=F.dtype)[None, None, :, None, :]
               + torch.einsum("eq,eqbi,eqam->eaibm", w2, FG, FG)).reshape(self.ne, 30, 30)
        Kup = torch.einsum("eq,eqai,qc->eaic", self.dx, FG, self.Np).reshape(self.ne, 30, 4)
        Kpp = -torch.einsum("eq,qc,qd->ecd", self.dx / self.lam, self.Np, self.Np)
        Ke = torch.zeros(self.ne, 34, 34, dtype=F.dtype)
        Ke[:, :30, :30] = Kuu
        Ke[:, :30, 30:] = Kup
        Ke[:, 30:, :30] = Kup.transpose(1, 2)
        Ke[:, 30:, 30:] = Kpp
        data = torch.zeros(self.nnz, dtype=F.dtype).index_add_(0, self.inv, Ke.reshape(-1)[self.keep])
        K = spr.csr_matrix((data.numpy(), self.indices, self.indptr), shape=(self.nfree, self.nfree))
        return R.numpy(), K


def solve_mixed(res, E_node, nu_node, phi, n_steps=4, tol=1e-10, max_steps=80, intorder=4, log=print):
    """Returns dict with mesh, bases, u (P2 vector dofs), p (P1 dofs), per-tet mu/lam and solver statistics."""
    from pypardiso import PyPardisoSolver
    t0 = time.time()
    msh, parent, hexes, nodes = bushing_tet_mesh(res)
    E_el = E_node[hexes].mean(axis=1)[parent]
    nu_el = nu_node[hexes].mean(axis=1)[parent]
    mu_el = E_el / (2 * (1 + nu_el))
    lam_el = E_el * nu_el / ((1 + nu_el) * (1 - 2 * nu_el))
    bu = fem.Basis(msh, fem.ElementVector(fem.ElementTetP2()), intorder=intorder)
    bp = fem.Basis(msh, fem.ElementTetP1(), intorder=intorder)
    nqp = bu.X.shape[1]
    MU = np.repeat(mu_el[:, None], nqp, axis=1)
    LAM = np.repeat(lam_el[:, None], nqp, axis=1)

    inner, outer, sym = boundary_node_sets(nodes, R_IN0, R_OUT, LZ, GROOVE_DEPTH, GROOVE_HALF_WIDTH)
    bf = msh.boundary_facets()
    fv = msh.facets[:, bf]
    f_in = bf[inner[fv].all(axis=0)]
    f_out = bf[outer[fv].all(axis=0)]
    f_sym = bf[sym[fv].all(axis=0)]
    D_in = bu.get_dofs(facets=f_in).all()
    D_out = bu.get_dofs(facets=f_out).all()
    D_sym = bu.get_dofs(facets=f_sym).all(["u^2"])
    D = np.unique(np.concatenate([D_in, D_out, D_sym]))
    comp = np.zeros(bu.N, int)
    for c, idx in enumerate(bu.split_indices()):
        comp[idx] = c
    loc_in = bu.doflocs[:, D_in]

    def dirichlet(u, fr):
        u[D_out] = 0.0
        u[D_sym] = 0.0
        ux, uy, uz = rigid_rotation_displacement(loc_in.T, LZ, fr * phi)
        val = np.stack([ux, uy, uz])
        u[D_in] = val[comp[D_in], np.arange(D_in.size)]

    @fem.LinearForm
    def r_u(v, w):
        return np.einsum("ij...,ij...->...", w["PK"], v.grad)

    @fem.BilinearForm
    def k_uu(du, v, w):
        Fit, dF, gv = w["Fit"], du.grad, v.grad
        a = np.einsum("il...,kl...->ik...", Fit, dF)
        return (w["mu"] * np.einsum("ij...,ij...->...", dF, gv)
                + w["MP"] * np.einsum("ik...,kj...,ij...->...", a, Fit, gv))

    @fem.BilinearForm
    def k_up(dp, v, w):
        return dp * np.einsum("ij...,ij...->...", w["Fit"], v.grad)

    @fem.LinearForm
    def r_p(q, w):
        return w["RP"] * q

    @fem.BilinearForm
    def k_pp(dp, q, w):
        return -dp * q / w["lam"]

    Nu, Np = bu.N, bp.N
    free = np.setdiff1d(np.arange(Nu + Np), D)
    stats = {"res": list(res), "n_tets": int(msh.t.shape[1]), "n_dof_u": int(Nu), "n_dof_p": int(Np),
             "n_dirichlet": int(D.size), "phi": float(phi)}

    asm_ = FastAssembler(msh, bu, bp, mu_el, lam_el, free, Nu, Np)
    stats["nnz"] = int(asm_.nnz)

    def attempt(nsteps):
        u, p = np.zeros(Nu), np.zeros(Np)
        solver = PyPardisoSolver(mtype=11)
        analysed = False
        hist, n_fact = [], 0
        try:
            for s in range(1, nsteps + 1):
                fr = s / nsteps
                dirichlet(u, fr)
                r0 = None
                for it in range(31):
                    out = asm_.assemble(u, p)
                    if out is None:
                        return None, None, hist + [[s, it, "J<=0"]], n_fact
                    R, K = out
                    nr = float(np.linalg.norm(R))
                    r0 = nr if r0 is None else r0
                    if it > 0 and nr <= tol * max(r0, 1e-30):
                        break
                    if it == 30 or not np.isfinite(nr):
                        return None, None, hist + [[s, it, "no convergence"]], n_fact
                    solver._check_A(K)
                    if not analysed:
                        solver.set_phase(11)
                        solver._call_pardiso(K, np.zeros(K.shape[0]))
                        analysed = True
                    solver.set_phase(22)
                    solver._call_pardiso(K, np.zeros(K.shape[0]))
                    solver.set_phase(33)
                    d = solver._call_pardiso(K, -R)
                    n_fact += 1
                    dd = np.zeros(Nu + Np)
                    dd[free] = d
                    u += dd[:Nu]
                    p += dd[Nu:]
                hist.append([s, it, nr])
            return u, p, hist, n_fact
        finally:
            try:
                solver.free_memory(everything=True)
            except Exception:
                pass

    nsteps = n_steps
    while True:
        u, p, hist, n_fact = attempt(nsteps)
        if u is not None or nsteps >= max_steps:
            break
        log(f"    mixed {res}: {nsteps} increments failed ({hist[-1]}), retrying with {2 * nsteps}")
        nsteps *= 2
    stats.update({"load_steps": nsteps, "n_factorizations": n_fact, "seconds": time.time() - t0,
                  "converged": u is not None, "newton_last": hist[-3:]})
    return {"mesh": msh, "bu": bu, "bp": bp, "u": u, "p": p, "mu_el": mu_el, "lam_el": lam_el, "stats": stats}


def _locate_tets(msh, pts):
    """Containing tetrahedron and barycentric/local coordinates of every point; points outside the straight-sided
    mesh are assigned to the nearest tetrahedron (by centroid) with clamped local coordinates (counted)."""
    from scipy.spatial import cKDTree
    P = msh.p.T
    T = msh.t.T
    p0 = P[T[:, 0]]
    Jm = np.stack([P[T[:, 1]] - p0, P[T[:, 2]] - p0, P[T[:, 3]] - p0], axis=2)      # (nt,3,3), columns
    Jinv = np.linalg.inv(Jm)
    cent = P[T].mean(axis=1)
    tree = cKDTree(cent)
    k = min(48, len(T))
    _, cand = tree.query(pts, k=k)
    elem = np.full(len(pts), -1)
    X = np.zeros((len(pts), 3))
    clamped = 0
    for i, x in enumerate(pts):
        best, bestv = None, -np.inf
        for e in np.atleast_1d(cand[i]):
            xi = Jinv[e] @ (x - p0[e])
            m = min(xi.min(), 1 - xi.sum())
            if m >= -1e-10:
                best = (e, xi)
                break
            if m > bestv:
                bestv, best = m, (e, xi)
        e, xi = best
        if min(xi.min(), 1 - xi.sum()) < -1e-10:
            clamped += 1
            xi = np.clip(xi, 0, 1)
            if xi.sum() > 1:
                xi = xi / xi.sum()
        elem[i], X[i] = e, xi
    return elem, X, Jinv, clamped


def mixed_stress_at_points(sol, pts):
    """Cauchy stress (n,3,3) of the mixed solution at physical points, with the mixed pressure field."""
    msh, bu, bp = sol["mesh"], sol["bu"], sol["bp"]
    elem, X, Jinv, clamped = _locate_tets(msh, pts)
    eu = bu.element_dofs[:, elem]                # (30, n)
    ep = bp.element_dofs[:, elem]                # (4, n)
    G = np.zeros((len(pts), 3, 3))
    pp = np.zeros(len(pts))
    sc = bu.elem.elem                                         # the scalar P2 element inside ElementVector
    dim = bu.elem.dim
    for i in range(eu.shape[0]):
        # ElementVector local dof i = scalar basis i // dim in component i % dim (skfem's own convention)
        _, dphi = sc.lbasis(X.T, i // dim)                    # dphi: (3 ref dirs, n)
        gphys = np.einsum("jn,njk->nk", dphi, Jinv[elem])     # (n, 3): d phi / d x_k
        G[:, i % dim, :] += sol["u"][eu[i]][:, None] * gphys
    for i in range(ep.shape[0]):
        phi, _ = bp.elem.lbasis(X.T, i)
        pp += sol["p"][ep[i]] * phi
    F = G + np.eye(3)[None]
    J = np.linalg.det(F)
    Fit = np.linalg.inv(F).transpose(0, 2, 1)
    mu = sol["mu_el"][elem][:, None, None]
    P = mu * (F - Fit) + pp[:, None, None] * Fit
    sig = np.einsum("nij,nkj->nik", P, F) / J[:, None, None]
    return sig, clamped, pp


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--levels", type=str, default="21,13,26;31,19,38;41,25,50;51,31,62")
    ap.add_argument("--samples", type=int, nargs="*", default=None, help="held-out sample indices (default: map samples)")
    ap.add_argument("--n_per_radius", type=int, default=10)
    ap.add_argument("--skip_refs", action="store_true", help="local tests: mixed levels only")
    ap.add_argument("--n_steps", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    import h5py
    import torch
    if os.environ.get("LSB_DJOB_NUMPROC"):
        torch.set_num_threads(int(os.environ["LSB_DJOB_NUMPROC"]))
    print("MX threads", torch.get_num_threads(), "MKL", os.environ.get("MKL_NUM_THREADS"), flush=True)
    from omar_pfem.revision_shoulder_check import common_points, CENTRES
    from omar_pfem.data.data_generate_B3 import groove_radius_of_curvature
    levels = [tuple(int(x) for x in s.split(",")) for s in a.levels.split(";")]
    hold = f"{a.run_dir}/b3_dataset_clean_holdout/dataset.h5"
    with h5py.File(hold, "r") as h5:
        E_all, nu_all, phi_all = h5["E_node"][:], h5["nu_node"][:], h5["phi"][:]
    if a.samples is None:
        cj = os.path.join(a.run_dir, "revision_2026_12", "common.json")
        a.samples = json.load(open(cj))["map_samples"] if os.path.exists(cj) else [0, 1, 2]
    out_json = os.path.join(a.out_dir, "mixed_up.json")
    out = json.load(open(out_json)) if os.path.exists(out_json) else {}
    out.update({"levels": [list(l) for l in levels], "samples": [int(s) for s in a.samples]})
    rho = groove_radius_of_curvature(GROOVE_DEPTH, GROOVE_HALF_WIDTH)
    pts_all, lab_all, wpt = common_points(2.0 * rho, a.n_per_radius)      # the shoulder check's own points
    out["n_points"] = {k: int((lab_all == k).sum()) for k in CENTRES}
    out["point_weight"] = float(wpt)
    print("MX points " + json.dumps(out["n_points"]), flush=True)

    stress = {}
    for si in a.samples:
        for lev in levels:
            key = f"s{si}_{lev[0]}_{lev[1]}_{lev[2]}"
            npz = os.path.join(a.out_dir, f"mixed_{key}.npz")
            if os.path.exists(npz):
                d = np.load(npz)
                stress[key] = {k: d[k] for k in d.files}
                continue
            E_n, nu_n = material_fields(E_all[si].astype(np.float64), nu_all[si].astype(np.float64), lev)
            sol = solve_mixed(lev, E_n, nu_n, float(phi_all[si]), n_steps=a.n_steps,
                              log=lambda m: print(m, flush=True))
            st = sol["stats"]
            out.setdefault("solves", {})[key] = st
            json.dump(out, open(out_json, "w"), indent=1)
            print(f"MX solve sample {si} level {lev}: {st['n_tets']:,} tets, {st['n_dof_u'] + st['n_dof_p']:,} dof, "
                  f"{st['load_steps']} increments, {st['n_factorizations']} factorizations, converged "
                  f"{st['converged']}, {st['seconds']:.0f} s", flush=True)
            if not st["converged"]:
                continue
            sig, clamped, pp = mixed_stress_at_points(sol, pts_all)
            rec = {"sigma": sig, "p_field": pp, "points": pts_all, "labels": lab_all}
            out["solves"][key]["points_clamped"] = int(clamped)
            np.savez_compressed(npz, **rec)
            stress[key] = rec
            json.dump(out, open(out_json, "w"), indent=1)
            del sol
    json.dump(out, open(out_json, "w"), indent=1)
    print("MX solves done", flush=True)


if __name__ == "__main__":
    main()
