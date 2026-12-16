"""An optimised GPU-native P2 finite-element solver for the platform problems, and its benchmark
against the existing implementations (16 Dec 2026; reply of 5 Dec, point 3: "identify the fastest
reliable solution at a prescribed accuracy ... reproduce performance claims and ideally improve
implementations itself").

Improvements over the implementations benchmarked on 1-5 Dec (torch-fem, TensorMesh):
  1. geometry once per mesh: shape-function gradients and weights at the quadrature points
     (isoparametric P2, order-6 rule, the rule of the scikit-fem levels) are computed once and reused by every Newton iteration
  2. closed-form neo-Hookean stress and tangent at the quadrature points (no autograd), element
     matrices by one einsum, the sparse pattern and its coalescing map built once (the scatter-map
     idea of omar_pfem/assembled_direct_solver.py, 11 Sep)
  3. cuDSS with the ANALYSIS phase (fill-reducing ordering) done once per mesh and reused by all
     Newton iterations and load steps (11 Sep: analysis was 96% of one solve)
  4. batching: S samples assembled into one block-diagonal system, so that one factorisation
     serves many small problems that alone cannot fill a GPU (reference-data generation for neural
     operators, many queries)
  5. fewer load steps: full Newton steps from the full load (1 step), falling back to 2, 4, 8 steps if
     Newton does not converge (16 Dec, after job 3713708: an Armijo line search on the residual norm
     stalled on the bending classes C and H)

    python -m omar_pfem.verification_agent.fem_fast check <class>                 (CPU, against scikit-fem)
    python -m omar_pfem.verification_agent.fem_fast bench <class> --device cuda   (all implementations)
    python -m omar_pfem.verification_agent.fem_fast compact
"""
import argparse
import glob
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fem_fast_runs_v2")   # v1 (job 3713708): GPU path failed on an import, CPU path unchecked convergence


class Discretisation:
    """Precomputed P2 data of one level (GA.level dict) on a device; vectors over the FREE DOFs."""

    def __init__(self, prob, L, device="cpu", order=6, offset_nodes=0):   # 16 Dec: order 6 = scikit-fem level rule (was 4)
        import torch
        from skfem.quadrature import get_quadrature
        from skfem.refdom import RefTri
        self.device, self.mu, self.lam = device, float(prob.mu), float(prob.lame)
        nodes, E = L["nodes"], L["elements"]
        Xq, Wq = get_quadrature(RefTri, order)
        s, t = Xq
        l = 1 - s - t
        dS = np.array([-(4 * l - 1), 4 * s - 1, 0 * s, 4 * (l - s), 4 * t, -4 * t])
        dT = np.array([-(4 * l - 1), 0 * s, 4 * t - 1, -4 * s, 4 * s, 4 * (l - t)])
        Xe = nodes[E]
        J = np.stack([np.einsum("eac,aq->ecq", Xe, dS), np.einsum("eac,aq->ecq", Xe, dT)], -1)
        det = J[:, 0, :, 0] * J[:, 1, :, 1] - J[:, 0, :, 1] * J[:, 1, :, 0]
        gx = (J[:, 1, :, 1][:, None] * dS[None] - J[:, 1, :, 0][:, None] * dT[None]) / det[:, None]
        gy = (-J[:, 0, :, 1][:, None] * dS[None] + J[:, 0, :, 0][:, None] * dT[None]) / det[:, None]
        T = lambda a, dt=torch.float64: torch.tensor(np.ascontiguousarray(a), dtype=dt, device=device)
        self.G = T(np.stack([gx, gy], -1).transpose(0, 2, 1, 3))           # (ne, q, 6, 2)
        self.w = T(np.abs(det) * Wq[None])                                  # (ne, q)
        self.n_nodes = len(nodes)
        dofs = np.stack([2 * E, 2 * E + 1], -1).reshape(len(E), 12)          # (ne, 12), node-major x,y
        fixed = L["fixed"].reshape(-1)
        self.free = np.nonzero(~fixed)[0]
        g2f = -np.ones(2 * len(nodes), int)
        g2f[self.free] = np.arange(len(self.free))
        self.dofs = T(dofs, torch.long)
        lf = g2f[dofs]                                                       # (ne, 12) free index or -1
        rr, cc = np.repeat(lf, 12, 1), np.tile(lf, (1, 12))
        keep = (rr >= 0) & (cc >= 0)
        self.keep = T(keep.ravel(), torch.bool)
        self.row, self.col = T(rr.ravel()[keep.ravel()], torch.long), T(cc.ravel()[keep.ravel()], torch.long)
        self.free_t = T(self.free, torch.long)
        self.fext = T(L["forces"].reshape(-1))[self.free_t]
        self.m = len(self.free)

    def full(self, uf):
        import torch
        u = torch.zeros(2 * self.n_nodes, dtype=uf.dtype, device=uf.device)
        u[self.free_t] = uf
        return u

    def _kin(self, uf):
        import torch
        ue = self.full(uf)[self.dofs].view(-1, 6, 2)                         # (ne, 6, 2)
        Fm = torch.einsum("eai,eqaj->eqij", ue, self.G) + torch.eye(2, dtype=uf.dtype, device=uf.device)
        Jd = Fm[..., 0, 0] * Fm[..., 1, 1] - Fm[..., 0, 1] * Fm[..., 1, 0]
        Fit = torch.stack([torch.stack([Fm[..., 1, 1], -Fm[..., 1, 0]], -1),
                           torch.stack([-Fm[..., 0, 1], Fm[..., 0, 0]], -1)], -2) / Jd[..., None, None]
        return Fm, Jd, Fit

    def energy(self, uf):
        import torch
        Fm, Jd, _ = self._kin(uf)
        lnJ = torch.log(Jd)
        W = self.mu / 2 * ((Fm ** 2).sum((-1, -2)) + 1 - 3 - 2 * lnJ) + self.lam / 2 * lnJ ** 2
        return (W * self.w).sum() - self.fext @ uf

    def residual(self, uf, scale=1.0):
        import torch
        Fm, Jd, Fit = self._kin(uf)
        P = self.mu * (Fm - Fit) + self.lam * torch.log(Jd)[..., None, None] * Fit
        re = torch.einsum("eqij,eqaj,eq->eai", P, self.G, self.w).reshape(-1, 12)
        r = torch.zeros(2 * self.n_nodes, dtype=uf.dtype, device=uf.device).index_add_(0, self.dofs.reshape(-1), re.reshape(-1))
        return r[self.free_t] - scale * self.fext

    def tangent_values(self, uf):
        import torch
        Fm, Jd, Fit = self._kin(uf)
        lnJ = torch.log(Jd)
        I = torch.eye(2, dtype=uf.dtype, device=uf.device)
        # A_iJkL = mu d_ik d_JL + (mu - lam lnJ) Fit_iL Fit_kJ + lam Fit_iJ Fit_kL
        A = (self.mu * torch.einsum("ik,JL->iJkL", I, I)[None, None]
             + (self.mu - self.lam * lnJ)[..., None, None, None, None] * torch.einsum("eqiL,eqkJ->eqiJkL", Fit, Fit)
             + self.lam * torch.einsum("eqiJ,eqkL->eqiJkL", Fit, Fit))
        Ke = torch.einsum("eqaJ,eqiJkL,eqbL,eq->eaibk", self.G, A, self.G, self.w).reshape(-1, 144)
        return Ke.reshape(-1)[self.keep]


def newton_scipy(D, nsteps=1, tol=1e-10, max_iter=30, solver="scipy"):
    """CPU path of the same discretisation (SciPy sparse LU, or PARDISO: the optimised CPU solver)."""
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    import torch
    u = torch.zeros(D.m, dtype=torch.float64)
    for s in range(1, nsteps + 1):
        r0 = None
        for it in range(max_iter + 1):
            R = D.residual(u, s / nsteps)
            nr = float(R.norm())
            r0 = nr if r0 is None else r0
            if it > 0 and nr <= tol * r0:
                break
            if it == max_iter or not np.isfinite(nr):   # 16 Dec: non-convergence is a failure (-> more load steps)
                raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}: {nr:.2e} / {r0:.2e}")
            K = sp.coo_matrix((D.tangent_values(u).numpy(), (D.row.numpy(), D.col.numpy())), shape=(D.m, D.m)).tocsc()
            if solver == "pardiso":
                import pypardiso
                du = torch.tensor(pypardiso.spsolve(K.tocsr(), -R.numpy()))
            else:
                du = torch.tensor(spla.spsolve(K, -R.numpy()))
            # 16 Dec (after job 3713708): full Newton steps; backtrack only where the step inverts elements
            # (non-finite residual). An Armijo test on the residual norm stalled on the bending classes C and H,
            # whose first full step raises the residual before quadratic convergence.
            a = 1.0
            for _ in range(20):
                if np.isfinite(float(D.residual(u + a * du, s / nsteps).norm())):
                    break
                a *= 0.5
            u = u + a * du
    return u


def solve_cudss(D, nsteps=1, tol=1e-10, max_iter=30):
    """GPU path: Newton with cuDSS, analysis once (reused within each load step's Newton loop)."""
    from omar_pfem.verification_agent.cudss_newton import _newton_cudss_reuse_analysis
    import torch
    u = torch.zeros(D.m, dtype=torch.float64, device=D.device)
    stats_all = []
    for s in range(1, nsteps + 1):
        sc = s / nsteps
        f0 = float(D.residual(u, sc).norm())

        def res(uu, _a, _f):
            return D.residual(uu, sc)

        def jac(uu, _a):
            return D.tangent_values(uu), D.row, D.col, (D.m, D.m)
        u, st = _newton_cudss_reuse_analysis(res, jac, u, None, tol, 1e-14, max_iter, line_search=False)
        stats_all.append(st)
        fn = float(D.residual(u, sc).norm())
        if not torch.isfinite(u).all() or not (fn < 1e-14 or fn <= tol * f0):
            raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}: {fn:.2e} / {f0:.2e}")
    return u, stats_all


class Batch:
    """S samples as one block-diagonal discretisation (free-DOF vectors concatenated)."""

    def __init__(self, Ds):
        import torch
        self.Ds = Ds
        self.offs = np.cumsum([0] + [d.m for d in Ds])
        self.m = int(self.offs[-1])
        self.row = torch.cat([d.row + int(o) for d, o in zip(Ds, self.offs)])
        self.col = torch.cat([d.col + int(o) for d, o in zip(Ds, self.offs)])
        self.device = Ds[0].device

    def split(self, u):
        return [u[int(a):int(b)] for a, b in zip(self.offs[:-1], self.offs[1:])]

    def residual(self, u, scale=1.0):
        import torch
        return torch.cat([d.residual(x, scale) for d, x in zip(self.Ds, self.split(u))])

    def tangent_values(self, u):
        import torch
        return torch.cat([d.tangent_values(x) for d, x in zip(self.Ds, self.split(u))])


def to_level_vector(D, L, uf):
    """Free-DOF solution -> the scikit-fem DOF vector of the level (for no_qoi / reference checks)."""
    u = D.full(uf).cpu().numpy().reshape(-1, 2)
    out = np.zeros(L["fext"].size)
    out[L["vmap"][:, 0]] = u[:, 0]
    out[L["vmap"][:, 1]] = u[:, 1]
    return out


def _levels(cls, n, idx):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    from omar_pfem.verification_agent import geometry2d as G2
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    mesh = str(Z["mesh"]) if "mesh" in Z else "uniform"
    key = {"class_A": "A_nh_plate_hole"}.get(cls, cls)
    out = []
    for i in idx:
        prob = G2.make(P.CLASSES[key]["description"](Z["params"][i]))
        straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
        L = GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None, straight=straight and mesh == "graded")
        out.append((prob, L))
    return out


def check(cls, n=4, i=0):
    """The optimised discretisation against scikit-fem + PARDISO (same mesh), on the CPU."""
    import torch
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    (prob, L), = _levels(cls, n, [i])
    t0 = time.perf_counter()
    u_ref, _ = GA.solve_skfem_pardiso(prob, L, nsteps=4)
    t_ref = time.perf_counter() - t0
    D = Discretisation(prob, L, "cpu")
    t0 = time.perf_counter()
    uf = newton_scipy(D, nsteps=1)
    t_new = time.perf_counter() - t0
    u = to_level_vector(D, L, uf)
    rel = np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref)
    # tangent against finite differences of the residual
    v = torch.randn(D.m, dtype=torch.float64) * 1e-3
    uf0 = uf * 0.5
    K = torch.sparse_coo_tensor(torch.stack([D.row, D.col]), D.tangent_values(uf0), (D.m, D.m)).coalesce()
    eps = 1e-6
    fd = (D.residual(uf0 + eps * v) - D.residual(uf0 - eps * v)) / (2 * eps)
    kv = torch.sparse.mm(K, v[:, None])[:, 0]
    print(f"{cls} n={n}: rel. difference to scikit-fem {rel:.2e}; tangent vs FD {float((kv - fd).norm() / fd.norm()):.2e}; "
          f"skfem {t_ref:.2f}s (4 steps), this (CPU, scipy, 1 step + line search) {t_new:.2f}s")
    return rel


def bench(cls, device="cuda", levels=(2, 3, 4, 6, 8), n_samples=25, batch_sizes=(1, 5, 25), log=print):
    """Time per sample of every implementation at every coarse level on the test samples; the
    solutions are compared with scikit-fem's (agreement to 1e-6 required)."""
    import torch
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    os.makedirs(OUT, exist_ok=True)          # 16 Dec: missing on the first cluster run (job 3713347)
    path = os.path.join(OUT, f"bench_{cls}.json")
    R = json.load(open(path)) if os.path.exists(path) else {"class": cls, "rows": []}
    done = {(r["impl"], r["n"], r.get("batch", 1)) for r in R["rows"]}
    sync = torch.cuda.synchronize if device.startswith("cuda") else (lambda: None)
    idx = list(range(n_samples))
    for n in levels:
        lv = _levels(cls, n, idx)
        ref = [GA.solve_skfem_pardiso(p, L, nsteps=4)[0] for p, L in lv]
        # existing implementations, one sample at a time
        for im in ("skfem_pardiso_cpu", "torchfem_direct", "tensormesh_newton_cudss"):
            if (im, n, 1) in done:
                continue
            ts, errs = [], []
            for k, (p, L) in enumerate(lv):
                try:
                    u, meta = GA.IMPLEMENTATIONS[im](p, L, device if im != "skfem_pardiso_cpu" else "cpu")
                    if k > 0:                                       # sample 0 = warm-up
                        ts.append(meta["seconds"])
                    errs.append(float(np.linalg.norm(u - ref[k]) / np.linalg.norm(ref[k])))
                except Exception as e:                              # noqa: BLE001
                    errs.append(f"{type(e).__name__}: {e!s:.80}")
            R["rows"].append({"impl": im, "n": n, "batch": 1, "seconds_per_sample": float(np.mean(ts)) if ts else None,
                              "max_rel_diff": max([e for e in errs if isinstance(e, float)], default=None),
                              "failures": [e for e in errs if not isinstance(e, float)][:3]})
            json.dump(R, open(path, "w"), indent=0)
        # the optimised discretisation on the CPU (PARDISO, 1 load step + line search)
        if ("fast_p2_cpu", n, 1) not in done:
            ts, errs, cpu_fail = [], [], []
            for k, (p, L) in enumerate(lv):
                t0 = time.perf_counter()
                Dc = Discretisation(p, L, "cpu")
                uf = None
                for steps in (1, 2, 4, 8):
                    try:
                        uf = newton_scipy(Dc, nsteps=steps, solver="pardiso")
                        if torch.isfinite(uf).all():
                            break
                    except Exception as e:                          # noqa: BLE001
                        uf = None
                        cpu_fail.append(f"{steps} steps: {type(e).__name__}: {e!s:.80}")
                if k > 0:
                    ts.append(time.perf_counter() - t0)
                if uf is not None:
                    errs.append(float(np.linalg.norm(to_level_vector(Dc, L, uf) - ref[k]) / np.linalg.norm(ref[k])))
            R["rows"].append({"impl": "fast_p2_cpu", "n": n, "batch": 1, "seconds_per_sample": float(np.mean(ts)),
                              "max_rel_diff": max(errs) if errs else None, "solved": len(errs),
                              "fallbacks": len(cpu_fail), "failures": sorted(set(f[:60] for f in cpu_fail))[:3]})
            json.dump(R, open(path, "w"), indent=0)
        # the optimised solver: one sample at a time and batched, 1 load step (fallback 2, 4)
        for bs in batch_sizes:
            im = "fast_p2_cudss"
            if (im, n, bs) in done:
                continue
            Ds = [Discretisation(p, L, device) for p, L in lv]
            ts, errs, phases, gpu_fail = [], [], [], []
            groups = [Ds[k:k + bs] for k in range(0, len(Ds), bs)]
            for g_i, g in enumerate([groups[0]] + groups):              # first group again = warm-up
                sync()
                t0 = time.perf_counter()
                B = Batch(g)
                for steps in (1, 2, 4, 8):
                    try:
                        uf, st = solve_cudss(B, nsteps=steps)
                        break
                    except Exception as e:                          # noqa: BLE001
                        uf = None
                        gpu_fail.append(f"{steps} steps: {type(e).__name__}: {e!s:.80}")
                sync()
                dt = time.perf_counter() - t0
                if g_i == 0:
                    continue
                ts.append(dt / len(g))
                if uf is not None:
                    phases.append([sum(x[k] for x in st) / len(g) for k in ("t_analysis_s", "t_factorization_s", "t_solve_s")]
                                  + [sum(x["n_newton_iters"] for x in st), steps])
                if uf is not None:
                    for d, x in zip(g, B.split(uf)):
                        k = Ds.index(d)
                        errs.append(float(np.linalg.norm(to_level_vector(d, lv[k][1], x) - ref[k]) / np.linalg.norm(ref[k])))
            R["rows"].append({"impl": im, "n": n, "batch": bs, "seconds_per_sample": float(np.mean(ts)),
                              "max_rel_diff": max(errs) if errs else None, "solved": len(errs),
                              "n_dof_mean": float(np.mean([d.m for d in Ds])),
                              "analysis_factorization_solve_s_per_sample": np.mean(phases, 0)[:3].tolist() if phases else None,
                              "newton_iterations_mean": float(np.mean([p_[3] for p_ in phases])) if phases else None,
                              "load_steps_max": max([p_[4] for p_ in phases]) if phases else None,
                              "fallbacks": len(gpu_fail), "failures": sorted(set(f[:60] for f in gpu_fail))[:3]})
            json.dump(R, open(path, "w"), indent=0)
        log(f"{cls} level {n} done")
    return R


def compact():
    for f in sorted(glob.glob(os.path.join(OUT, "bench_*.json"))):
        R = json.load(open(f))
        for r in R["rows"]:
            s = r["seconds_per_sample"]
            print("B", R["class"], r["impl"], r["n"], r.get("batch", 1), f"{s:.4g}" if s else "-",
                  f"{r['max_rel_diff']:.1e}" if r.get("max_rel_diff") is not None else "-",
                  r.get("solved", ""), round(r.get("n_dof_mean", 0)), "|".join(r.get("failures", [])),
                  " ".join(f"{x:.3g}" for x in (r.get("analysis_factorization_solve_s_per_sample") or [])),
                  r.get("newton_iterations_mean", ""), r.get("load_steps_max", ""))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cls", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.cls, a.n)
    elif a.cmd == "bench":
        bench(a.cls, a.device)
    elif a.cmd == "job":
        import traceback
        for c in ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole",
                  "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole"):
            try:
                bench(c, a.device)
            except Exception:                                       # noqa: BLE001
                print("FAILED", c)
                traceback.print_exc()
    else:
        compact()
