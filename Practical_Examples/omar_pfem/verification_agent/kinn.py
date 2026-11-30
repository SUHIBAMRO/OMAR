"""KINN (Kolmogorov-Arnold-Informed Neural Network, Wang, Sun, Bai, Anitescu, Eshaghi, Zhuang,
Rabczuk, Liu, arXiv 2406.11045) in its energy form (KINN-DEM), implemented for the comparison with
GPU FEM requested on 30 Nov 2026 ("implement KINN and compare it against the GPU optimized FEM
solvers we have and see what it finds").

Settings taken from Section 4.2.2 of the paper (plate with a central hole), where KINN-DEM was the
most accurate network variant:
  KAN architecture [2, 5, 5, 5, 2], B-spline order 3, grid size 10, grid range [0, 20] (inputs in
  mm, not normalized); DEM loss = internal energy - external work; admissible field
  u_x = x * N_x(x), u_y = y * N_y(x) (symmetry conditions u_x = 0 at x = 0, u_y = 0 at y = 0);
  triangular-grid integration (the paper: more accurate than Monte Carlo for DEM), about 75,000
  domain points; 1,000 points on the loaded edge.
Choices NOT stated in the paper (recorded as such): the KAN layer follows the widely used
"efficient-KAN" form (SiLU base branch + B-spline branch); displacements are output in units of
the scale t L / E (the paper's Appendix E scale normalization is not reproduced exactly); Adam with
learning rate 1e-3 followed by L-BFGS; float64.

Two problems:
  plate_le   the paper's problem: linear elastic plane stress, E = 1000, nu = 0.3, t = 100 N/mm
  plate_nh   2D static hyperelasticity (the focus of 30 Nov): compressible neo-Hookean plane strain,
             the verified problem nh_plate_hole_pe (10 x 10, r = 1, E = 50, nu = 0.3, t = 1)

Every record stores the wall time, the relative L2 displacement error against a fine FE solution,
and the errors of the strain energy and point displacements against the numerically verified
references, so that the time to reach a given accuracy can be compared with FEM.
"""
import json
import math
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "kinn_runs")
PROBLEMS = {"plate_le": "OA_W4404468356", "plate_nh": "nh_plate_hole_pe"}


# ------------------------------------------------------------------ KAN -------------------
def kan_net(widths=(2, 5, 5, 5, 2), grid_size=10, order=3, grid_range=(0.0, 20.0), dtype=None):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    class KANLinear(nn.Module):
        def __init__(self, nin, nout):
            super().__init__()
            a, b = grid_range
            h = (b - a) / grid_size
            g = torch.arange(-order, grid_size + order + 1, dtype=torch.float64) * h + a
            self.register_buffer("grid", g.expand(nin, -1).contiguous())
            self.base_weight = nn.Parameter(torch.empty(nout, nin, dtype=torch.float64))
            self.spline_weight = nn.Parameter(torch.empty(nout, nin, grid_size + order, dtype=torch.float64))
            self.spline_scaler = nn.Parameter(torch.empty(nout, nin, dtype=torch.float64))
            nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5))
            nn.init.normal_(self.spline_weight, std=0.1 / grid_size)
            nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5))

        def bases(self, x):                                   # x (B, nin) -> (B, nin, G + k)
            g = self.grid
            x = x.unsqueeze(-1)
            B = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
            for k in range(1, order + 1):
                B = ((x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * B[..., :-1]
                     + (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * B[..., 1:])
            return B

        def forward(self, x):
            base = Fn.linear(Fn.silu(x), self.base_weight)
            w = (self.spline_weight * self.spline_scaler.unsqueeze(-1)).reshape(self.base_weight.shape[0], -1)
            spl = Fn.linear(self.bases(x).reshape(x.shape[0], -1), w)
            return base + spl

    return nn.Sequential(*[KANLinear(a, b) for a, b in zip(widths[:-1], widths[1:])])


# ------------------------------------------------------------------ problem data ---------
def setup(name, n_mesh=None, n_edge=1000, device="cpu"):
    """Integration points (triangular grid: quadrature of a gmsh P2 mesh of the domain), the loaded
    edge points, the fine FE reference field at the integration points and the verified QoIs."""
    import skfem as fem
    import torch
    from omar_pfem.verification_agent import geometry2d as G2
    run = json.load(open(os.path.join(HERE, "autonomous_runs", PROBLEMS[name], "run.json")))
    d = {k: v for k, v in run["description"].items() if k != "assumed"}
    prob = G2.make(d)
    ref_q = {q: e["limit"] for q, e in run["certified_info"].items()}
    L = float(max(max(p) for p in d["domain"]["outer"]))
    n_mesh = n_mesh or 48
    msh, el = prob.build_mesh(n_mesh, None, "P2")
    b = fem.Basis(msh, fem.ElementVector(el), intorder=2)       # 3 points per triangle
    xq = b.global_coordinates().value.reshape(2, -1).T          # (Nq, 2)
    wq = b.dx.reshape(-1)
    # the fine FE reference field at the integration points (P2, the finest stored level the
    # pipeline solves quickly); its error is far below the accuracies compared
    cache = os.path.join(OUT, f"reference_{name}_mesh{n_mesh}.npy")
    if os.path.exists(cache):
        uref = np.load(cache)
    else:
        uref = fe_reference_field(prob, xq)
        os.makedirs(OUT, exist_ok=True)
        np.save(cache, uref)
    tx, ty = next(bc["t"] for bc in d["bcs"] if bc["type"] == "traction")
    s = (np.arange(n_edge) + 0.5) / n_edge * L
    xe = np.c_[np.full(n_edge, L), s]
    we = np.full(n_edge, L / n_edge)
    T = lambda a: torch.tensor(a, dtype=torch.float64, device=device)
    return {"name": name, "prob": prob, "desc": d, "L": L, "xq": T(xq), "wq": T(wq), "uref": T(uref),
            "xe": T(xe), "we": T(we), "t": (float(tx), float(ty)), "ref_q": ref_q,
            "points": d.get("points", {}), "n_quad": int(xq.shape[0]),
            "material": d.get("material", "linear_elastic"), "plane": d.get("plane", "strain"),
            "E": float(d["E"]), "nu": float(d["nu"])}


def fe_reference_field(prob, xq, n_ref=128):
    """Displacement of a fine FE solution (P2, level n_ref) at the points xq."""
    import skfem as fem
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    if getattr(prob, "material", "linear_elastic") == "neo_hookean":
        Lv = GA.level(prob, n_ref)
        u, _ = GA.solve_skfem_pardiso(prob, Lv)
        b = Lv["bv"]
    else:
        u, b = _linear_fe(prob, n_ref)
    return _probe_vec(b, u, xq)


def _probe_vec(b, u, xq):
    """Values of a P2 vector field (vector basis b, coefficients u) at arbitrary points xq (N, 2).
    scikit-fem has no point finder for curved (quadratic) triangles: the cell is found on the
    straight-sided triangulation of the same vertices, the local coordinates by Newton's method on
    the quadratic map, and the field by the P2 shape functions (node order: vertices, then edges
    (0,1), (1,2), (0,2), checked against the straight-edge midpoints)."""
    import skfem as fem
    msh = b.mesh
    bs = fem.Basis(msh, fem.ElementTriP2())
    vmap = np.zeros((bs.N, 2), int)
    for i in range(6):
        vmap[bs.element_dofs[i], 0] = b.element_dofs[2 * i]
        vmap[bs.element_dofs[i], 1] = b.element_dofs[2 * i + 1]
    # matplotlib's trapezoid-map finder: O(N log N) memory and time (scikit-fem's finder tried to
    # allocate 83 GB for 80 thousand points)
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(msh.p[0], msh.p[1], msh.t.T)
    cells = tri.get_trifinder()(xq[:, 0], xq[:, 1])
    if (cells < 0).any():                       # a point on a hole edge between chord and arc
        from scipy.spatial import cKDTree
        cen = msh.p[:, msh.t].mean(axis=1).T
        miss = cells < 0
        cells[miss] = cKDTree(cen).query(xq[miss])[1]
    ed = bs.element_dofs[:, cells]                                # (6, N)
    X = bs.doflocs[:, ed]                                         # (2, 6, N)

    def N(xi, et):
        l = 1 - xi - et
        return np.stack([l * (2 * l - 1), xi * (2 * xi - 1), et * (2 * et - 1),
                         4 * xi * l, 4 * xi * et, 4 * et * l])
    def dN(xi, et):
        l = 1 - xi - et
        dxi = np.stack([-(4 * l - 1), 4 * xi - 1, 0 * xi, 4 * (l - xi), 4 * et, -4 * et])
        det = np.stack([-(4 * l - 1), 0 * xi, 4 * et - 1, -4 * xi, 4 * xi, 4 * (l - et)])
        return dxi, det
    # start from the straight-triangle coordinates
    A = X[:, 1] - X[:, 0]
    B = X[:, 2] - X[:, 0]
    r = xq.T - X[:, 0]
    dt = A[0] * B[1] - A[1] * B[0]
    xi = (r[0] * B[1] - r[1] * B[0]) / dt
    et = (A[0] * r[1] - A[1] * r[0]) / dt
    for _ in range(20):
        Nv = N(xi, et)
        x = np.einsum("dkn,kn->dn", X, Nv)
        dxi, det = dN(xi, et)
        J = np.stack([np.einsum("dkn,kn->dn", X, dxi), np.einsum("dkn,kn->dn", X, det)], 1)  # (2,2,N)
        res = xq.T - x
        dJ = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
        dxi_ = (J[1, 1] * res[0] - J[0, 1] * res[1]) / dJ
        det_ = (-J[1, 0] * res[0] + J[0, 0] * res[1]) / dJ
        xi, et = xi + dxi_, et + det_
        if np.abs(res).max() < 1e-13 * np.abs(xq).max():
            break
    Nv = N(xi, et)
    U = np.stack([u[vmap[:, 0]], u[vmap[:, 1]]])                  # (2, Nn)
    return np.einsum("dkn,kn->nd", U[:, ed], Nv)


def _linear_fe(prob, n):
    """Linear elastic P2 solve on the pipeline's mesh, loads and supports (plane stress/strain)."""
    import pypardiso
    import skfem as fem
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    msh, el = prob.build_mesh(n, None, "P2")
    b = fem.Basis(msh, fem.ElementVector(el), intorder=6)
    D, f = GA.dirichlet_and_load(prob, msh, b)
    E, nu = prob.desc["E"], prob.desc["nu"]
    if prob.desc.get("plane", "strain") == "stress":
        lam, mu = E * nu / (1 - nu ** 2), E / (2 * (1 + nu))
    else:
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    from skfem.models.elasticity import linear_elasticity
    K = fem.asm(linear_elasticity(lam, mu), b)
    u = fem.solve(*fem.condense(K, f, D=D), solver=lambda A, r: pypardiso.spsolve(A.tocsr(), r))
    return u, b


# ------------------------------------------------------------------ DEM -------------------
def energy_density(S, gradu):
    """gradu (N, 2, 2): d u_i / d x_j."""
    import torch
    E, nu = S["E"], S["nu"]
    if S["material"] == "neo_hookean":                          # plane strain, F33 = 1
        mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
        F = torch.eye(2, dtype=gradu.dtype, device=gradu.device) + gradu
        J = torch.linalg.det(F)
        I1 = (F * F).sum((1, 2)) + 1.0
        lnJ = torch.log(J)
        return 0.5 * mu * (I1 - 3.0) - mu * lnJ + 0.5 * lam * lnJ ** 2
    eps = 0.5 * (gradu + gradu.transpose(1, 2))
    if S["plane"] == "stress":
        lam, mu = E * nu / (1 - nu ** 2), E / (2 * (1 + nu))
    else:
        lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    tr = eps[:, 0, 0] + eps[:, 1, 1]
    return 0.5 * lam * tr ** 2 + mu * (eps ** 2).sum((1, 2))


def displacement(net, x, S):
    """Admissible field: u_x = x * N_x, u_y = y * N_y, in units of t L / E."""
    import torch
    scale = S["t"][0] * S["L"] / S["E"] / S["L"]                # per unit length of x
    o = net(x)
    return torch.stack([x[:, 0] * o[:, 0], x[:, 1] * o[:, 1]], 1) * scale


def losses(net, S):
    import torch
    x = S["xq"].clone().requires_grad_(True)
    u = displacement(net, x, S)
    g0 = torch.autograd.grad(u[:, 0].sum(), x, create_graph=True)[0]
    g1 = torch.autograd.grad(u[:, 1].sum(), x, create_graph=True)[0]
    gradu = torch.stack([g0, g1], 1)
    W = (energy_density(S, gradu) * S["wq"]).sum()
    ue = displacement(net, S["xe"], S)
    work = ((ue[:, 0] * S["t"][0] + ue[:, 1] * S["t"][1]) * S["we"]).sum()
    return W - work, W, u


def metrics(net, S):
    import torch
    _, W, u = losses(net, S)
    u = u.detach()
    num = ((u - S["uref"]) ** 2).sum(1) @ S["wq"]
    den = (S["uref"] ** 2).sum(1) @ S["wq"]
    out = {"rel_L2_displacement": float(torch.sqrt(num / den)), "strain_energy": float(W)}
    for q, (px, py, comp) in S["points"].items():
        up = displacement(net, torch.tensor([[px, py]], dtype=torch.float64, device=S["xq"].device), S)
        out[q] = float(up[0, 0 if comp == "x" else 1])
    out["rel_err"] = {q: abs(out[q] - v) / abs(v) for q, v in S["ref_q"].items() if q in out}
    return out


def train(name, device="cpu", adam_epochs=2000, lbfgs_iters=50, record_every=50, seed=0,
          n_mesh=None, log=print):
    import torch
    torch.manual_seed(seed)
    S = setup(name, n_mesh=n_mesh, device=device)
    net = kan_net(grid_range=(0.0, S["L"])).to(device)
    nparam = sum(p.numel() for p in net.parameters())
    hist = []
    sync = (lambda: torch.cuda.synchronize()) if str(device).startswith("cuda") else (lambda: None)
    t_train = 0.0

    def record(stage, it):
        m = metrics(net, S)
        hist.append({"stage": stage, "iter": it, "train_seconds": t_train, **m})
        log(f"{name} {stage} {it:6d} t={t_train:8.2f}s L2={m['rel_L2_displacement']:.3e} "
            + " ".join(f"{q}={e:.2e}" for q, e in m["rel_err"].items()))

    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    record("adam", 0)
    for it in range(1, adam_epochs + 1):
        sync()
        t0 = time.perf_counter()
        opt.zero_grad()
        loss = losses(net, S)[0]
        loss.backward()
        opt.step()
        sync()
        t_train += time.perf_counter() - t0
        if it % record_every == 0:
            record("adam", it)
    # tolerance_grad/tolerance_change 0: with the defaults L-BFGS stopped at once on this loss
    # (found in the first CPU test, 30 Nov); 20 inner iterations per recorded step
    lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=20, history_size=50,
                           line_search_fn="strong_wolfe", tolerance_grad=0.0, tolerance_change=0.0)

    def closure():
        lb.zero_grad()
        l = losses(net, S)[0]
        l.backward()
        return l
    for it in range(1, lbfgs_iters + 1):
        sync()
        t0 = time.perf_counter()
        lb.step(closure)
        sync()
        t_train += time.perf_counter() - t0
        record("lbfgs", it * 20)
    res = {"problem": name, "device": str(device), "n_param": nparam, "n_quad": S["n_quad"],
           "seed": seed, "history": hist}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, f"{name}_{device}_seed{seed}.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    import argparse
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("problem")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--adam", type=int, default=2000)
    ap.add_argument("--lbfgs", type=int, default=50, help="L-BFGS steps of 20 iterations")
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_mesh", type=int, default=None)
    a = ap.parse_args()
    train(a.problem, a.device, a.adam, a.lbfgs, a.every, a.seed, a.n_mesh)
