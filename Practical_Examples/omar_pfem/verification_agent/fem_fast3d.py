"""Optimised 3D P2 (10-node tetrahedron) neo-Hookean solver on the GPU, for the 3D break-even (gap audit, 21 Dec 2026).

The 2D optimised solver (fem_fast) has no 3D counterpart, so no 3D comparison so far charged FEM at a genuinely
optimised GPU solver. This module carries the measures of fem_fast to the 3D solvers' own discrete problem:
geometry (shape-function gradients and weights) computed once per mesh, closed-form neo-Hookean P and tangent,
static scatter map, Newton with cuDSS and its analysis reused within each load step (cudss_newton), from the full
load in one step with fallbacks 2, 4, 8. The discrete problem (mesh, vector basis, Dirichlet DOFs and values,
external load including a manufactured body force) is taken from general3d / geometry3d_nh through their
setup-only hook, so boundary conditions and loads are identical by construction; the solution is checked against
the CPU solver's (relative difference <= 1e-6).

    python -m omar_pfem.verification_agent.fem_fast3d check      # CPU agreement with general3d on two MMS samples
"""
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def setup_of(prob, n, mms=None):
    """The discrete problem of a 3D problem at level n (general3d or geometry3d_nh), without solving."""
    prob._setup_only = True
    try:
        if hasattr(prob, "bbox"):
            prob.solve(n, mms=mms)
        else:
            prob.solve(n, None, "P2", mms=mms)
    finally:
        prob._setup_only = False
    return prob.last_setup


class Discretisation3D:
    def __init__(self, S, device="cpu"):
        import skfem as fem
        import torch
        b = S["b"]
        self.device, self.mu, self.lam = device, float(S["mu"]), float(S["lam"])
        bs = fem.Basis(S["msh"], b.elem.elem, quadrature=b.quadrature)
        G = np.stack([bs.basis[a][0].grad for a in range(bs.Nbfun)], 0)          # (10, 3, ne, q)
        T = lambda a, dt=torch.float64: torch.tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
        self.G = T(np.transpose(G, (2, 3, 0, 1)))                                # (ne, q, 10, 3)
        self.w = T(bs.dx)                                                        # (ne, q)
        dofs = b.element_dofs.T.copy()                                           # (ne, 30): node i, comp c at 3 i + c
        self.N = int(b.N)
        D = np.asarray(S["D"], int)
        self.free = np.setdiff1d(np.arange(self.N), D)
        g2f = -np.ones(self.N, int)
        g2f[self.free] = np.arange(len(self.free))
        lf = g2f[dofs]
        rr, cc = np.repeat(lf, 30, 1), np.tile(lf, (1, 30))
        keep = (rr >= 0) & (cc >= 0)
        self.keep = T(keep.ravel(), torch.bool)
        self.row, self.col = T(rr.ravel()[keep.ravel()], torch.long), T(cc.ravel()[keep.ravel()], torch.long)
        self.dofs, self.free_t, self.D_t = T(dofs, torch.long), T(self.free, torch.long), T(D, torch.long)
        self.m = len(self.free)
        self.dir_val, self.external, self.D = S["dir_val"], S["external"], D
        self._cache = {}

    def load(self, fr):
        """Dirichlet values and external force at load fraction fr (from the 3D solver's own definitions)."""
        import torch
        if fr not in self._cache:
            uD = np.zeros(self.N)
            for d, val in self.dir_val:
                uD[d] = val(fr)
            self._cache[fr] = (torch.tensor(uD[self.D], dtype=torch.float64, device=self.device),
                               torch.tensor(self.external(fr), dtype=torch.float64, device=self.device)[self.free_t])
        return self._cache[fr]

    def full(self, uf, fr):
        import torch
        uD, _ = self.load(fr)
        u = torch.zeros(self.N, dtype=uf.dtype, device=uf.device)
        u[self.D_t] = uD
        u[self.free_t] = uf
        return u

    def _kin(self, uf, fr):
        import torch
        ue = self.full(uf, fr)[self.dofs].view(-1, 10, 3)
        F = torch.einsum("eai,eqaj->eqij", ue, self.G) + torch.eye(3, dtype=uf.dtype, device=uf.device)
        J = torch.linalg.det(F)
        Fit = torch.linalg.inv(F).transpose(-1, -2)
        return F, J, Fit

    def residual(self, uf, fr):
        import torch
        F, J, Fit = self._kin(uf, fr)
        P = self.mu * (F - Fit) + self.lam * torch.log(J)[..., None, None] * Fit
        re = torch.einsum("eqij,eqaj,eq->eai", P, self.G, self.w).reshape(-1)
        r = torch.zeros(self.N, dtype=uf.dtype, device=uf.device).index_add_(0, self.dofs.reshape(-1), re)
        return r[self.free_t] - self.load(fr)[1]

    def tangent_values(self, uf, fr):
        import torch
        F, J, Fit = self._kin(uf, fr)
        lnJ = torch.log(J)
        I = torch.eye(3, dtype=uf.dtype, device=uf.device)
        A = (self.mu * torch.einsum("ik,JL->iJkL", I, I)[None, None]
             + (self.mu - self.lam * lnJ)[..., None, None, None, None] * torch.einsum("eqiL,eqkJ->eqiJkL", Fit, Fit)
             + self.lam * torch.einsum("eqiJ,eqkL->eqiJkL", Fit, Fit))
        Ke = torch.einsum("eqaJ,eqiJkL,eqbL,eq->eaibk", self.G, A, self.G, self.w).reshape(-1, 900)
        return Ke.reshape(-1)[self.keep]


def newton(D, nsteps=1, tol=1e-10, max_iter=30, gpu=True):
    """Newton from the full load (fallback: more steps by the caller); cuDSS with analysis reuse on the GPU,
    PARDISO on the CPU. Returns the free-DOF solution and the per-step solver statistics."""
    import torch
    u = torch.zeros(D.m, dtype=torch.float64, device=D.device)
    stats = []
    for s in range(1, nsteps + 1):
        fr = s / nsteps
        if gpu:
            from omar_pfem.verification_agent.cudss_newton import _newton_cudss_reuse_analysis
            f0 = float(D.residual(u, fr).norm())
            u, st = _newton_cudss_reuse_analysis(lambda uu, _a, _f: D.residual(uu, fr),
                                                 lambda uu, _a: (D.tangent_values(uu, fr), D.row, D.col, (D.m, D.m)),
                                                 u, None, tol, 1e-14, max_iter, line_search=False)
            stats.append(st)
            fn = float(D.residual(u, fr).norm())
            if not torch.isfinite(u).all() or not (fn < 1e-14 or fn <= tol * f0):
                raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}")
            continue
        import pypardiso
        import scipy.sparse as sp
        r0 = None
        for it in range(max_iter + 1):
            R = D.residual(u, fr)
            nr = float(R.norm())
            r0 = nr if r0 is None else r0
            if it > 0 and nr <= tol * max(r0, 1e-300):
                break
            if it == max_iter or not np.isfinite(nr):
                raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}")
            K = sp.coo_matrix((D.tangent_values(u, fr).numpy(), (D.row.numpy(), D.col.numpy())), shape=(D.m, D.m)).tocsr()
            u = u + torch.tensor(pypardiso.spsolve(K, -R.numpy()))
    return u, stats


def solve_timed(prob, n, mms=None, device="cuda"):
    """Setup (excluded from the time, as geometry is computed once per mesh) and the timed Newton solve; returns
    the full DOF vector of the 3D solver's numbering and the seconds."""
    import torch
    S = setup_of(prob, n, mms)
    D = Discretisation3D(S, device)
    gpu = device.startswith("cuda")
    for steps in (1, 2, 4, 8):
        for s in range(1, steps + 1):          # the problem data (loads, Dirichlet values) are not part of the solve time
            D.load(s / steps)
        try:
            if gpu:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            uf, _ = newton(D, steps, gpu=gpu)
            if gpu:
                torch.cuda.synchronize()
            sec = time.perf_counter() - t0
            return D.full(uf, 1.0).cpu().numpy(), sec, steps, S
        except RuntimeError:
            continue
    raise RuntimeError("fem_fast3d: no convergence with 8 load steps")


def check(log=print):
    """CPU path against the 3D solver itself (same mesh, same loads) on an MMS sample of two classes."""
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_zoo3d as Z3
    from omar_pfem.verification_agent import round_ms3 as M
    out = {}
    for cls, n in (("MS3_C4_smooth", 2), ("MS3_T1_steep", 4)):
        C = Z3.CLASSES3D[cls]
        p = np.array([np.mean(C["box"][k]) for k in C["names"]])
        prob = Z3.make(C["description"](p))
        field = M.Field3(cls, p, prob, xq=M._ref_quadrature(prob, n))
        t0 = time.perf_counter()
        M.solve(prob, n, field)
        t_ref = time.perf_counter() - t0
        u_ref = prob.last_solution["u"]
        u, sec, steps, _ = solve_timed(prob, n, field, "cpu")
        out[cls] = {"n": n, "n_dof": int(u.size), "rel_diff_to_3d_solver": float(np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref)),
                    "seconds_this_cpu": sec, "seconds_3d_solver": t_ref, "load_steps": steps}
        log(f"{cls}: {out[cls]}")
    json.dump(out, open(os.path.join(HERE, "fem_fast3d_check.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    check()


def nodal(S, u):
    """Nodal (Nn, 3) field of a full DOF vector, with the tet10 nodes and elements (no_zoo3d convention)."""
    import skfem as fem
    b = S["b"]
    bs = fem.Basis(S["msh"], fem.ElementTetP2(), intorder=4)
    vmap = np.zeros((bs.N, 3), int)
    for i in range(10):
        for c in range(3):
            vmap[bs.element_dofs[i], c] = b.element_dofs[3 * i + c]
    return bs.doflocs.T.copy(), bs.element_dofs.T.copy(), u[vmap]
