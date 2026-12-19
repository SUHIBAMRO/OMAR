"""Round S (19 Dec 2026): iterative linear solvers and preconditioners inside the optimised P2 Newton solver,
against the direct solvers, from the platform's levels up to 3e5 unknowns (reply of 5 Dec, point 3: "investigate
element formulations, refinement strategies, assembly, solvers and preconditioners ... identify the fastest
reliable solution at a prescribed accuracy").

The discretisation (geometry, closed-form neo-Hookean residual and tangent, scatter pattern) is fem_fast's.
Newton: full load, falling back to 2, 4, 8 load steps; inexact Newton for the iterative solvers, with the
linear tolerance eta_k = clip(0.1 * |R_k| / |R_0|, 1e-12, 1e-2) (superlinear convergence, the same nonlinear
tolerance 1e-10 as the direct solvers). Linear solvers:
  direct_gpu_cudss   cuDSS, analysis reused (fem_fast.solve_cudss), the GPU reference
  direct_cpu_pardiso PARDISO (fem_fast.newton_scipy)
  cg_jacobi_gpu      preconditioned CG in torch on the GPU, Jacobi preconditioner
  cg_amg_gpu         CG on the GPU with a smoothed-aggregation AMG V-cycle (pyamg setup on the CPU with the
                     three rigid-body modes as near-null space, hierarchy moved to the GPU, damped-Jacobi
                     smoothing, Cholesky on the coarsest level), set up at every Newton iteration
  cg_amg_gpu_frozen  the same, set up once per load step and reused by its Newton iterations
  cg_amg_cpu         SciPy CG with the pyamg preconditioner (CPU)
  gmres_ilu_cpu      SciPy GMRES(50) with an incomplete LU (drop tolerance 1e-4, fill factor 10) (CPU)
Every solution is compared with the cuDSS solution of the same sample (agreement to 1e-8 required).

    python -m omar_pfem.verification_agent.fem_iter check <class> [level]      (CPU, all solvers)
    python -m omar_pfem.verification_agent.fem_iter bench <class> --device cuda
    python -m omar_pfem.verification_agent.fem_iter compact
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from omar_pfem.verification_agent import fem_fast as FF

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fem_iter_runs")
LEVELS = (4, 8, 16, 32, 64, 128)
SOLVERS = ("direct_gpu_cudss", "direct_cpu_pardiso", "cg_jacobi_gpu", "cg_amg_gpu", "cg_amg_gpu_frozen", "cg_amg_cpu",
           "gmres_ilu_cpu")
TIME_CAP = 600.0          # seconds per solve; beyond it the solve counts as failed


class LinearFailure(RuntimeError):
    pass


def rigid_modes(D, L):
    """Translations x, y and the in-plane rotation on the free DOFs (near-null space for AMG)."""
    nodes = L["nodes"]
    g = D.free
    node, comp = g // 2, g % 2
    B = np.zeros((D.m, 3))
    B[comp == 0, 0] = 1.0
    B[comp == 1, 1] = 1.0
    x, y = nodes[node, 0], nodes[node, 1]
    B[:, 2] = np.where(comp == 0, -y, x)
    return B


def scipy_matrix(D, vals):
    import scipy.sparse as sp
    v = vals.detach().cpu().numpy()
    return sp.coo_matrix((v, (D.row.cpu().numpy(), D.col.cpu().numpy())), shape=(D.m, D.m)).tocsr()


def torch_csr(M, device):
    import torch
    M = M.tocsr()
    M.sort_indices()
    return torch.sparse_csr_tensor(torch.tensor(M.indptr, dtype=torch.int64), torch.tensor(M.indices, dtype=torch.int64),
                                   torch.tensor(M.data, dtype=torch.float64), size=M.shape).to(device)


def pcg_torch(A, b, prec, rtol, maxiter, t_end):
    """Preconditioned CG (torch, any device); A a sparse CSR tensor, prec a callable."""
    import torch
    x = torch.zeros_like(b)
    r = b.clone()
    z = prec(r)
    p = z.clone()
    rz = torch.dot(r, z)
    nb = float(b.norm())
    if nb == 0:
        return x, 0
    for k in range(1, maxiter + 1):
        Ap = torch.mv(A, p)
        alpha = rz / torch.dot(p, Ap)
        x += alpha * p
        r -= alpha * Ap
        if float(r.norm()) <= rtol * nb:
            return x, k
        if time.perf_counter() > t_end:
            raise LinearFailure(f"time cap in CG after {k} iterations")
        z = prec(r)
        rz_new = torch.dot(r, z)
        p = z + (rz_new / rz) * p
        rz = rz_new
    raise LinearFailure(f"CG not converged in {maxiter} iterations: {float(r.norm()) / nb:.1e}")


class AMGTorch:
    """Smoothed-aggregation hierarchy from pyamg, applied as a symmetric V-cycle on any torch device."""

    def __init__(self, K, B, device, presmooth=2, omega=2.0 / 3.0):
        import pyamg
        import torch
        ml = pyamg.smoothed_aggregation_solver(K, B=B, max_coarse=400, keep=False)
        self.A = [torch_csr(lv.A, device) for lv in ml.levels]
        self.P = [torch_csr(lv.P, device) for lv in ml.levels[:-1]]
        self.R = [torch_csr(lv.P.T.tocsr(), device) for lv in ml.levels[:-1]]
        self.Dinv = [torch.tensor(1.0 / lv.A.diagonal(), dtype=torch.float64, device=device) for lv in ml.levels]
        Ac = torch.tensor(ml.levels[-1].A.toarray(), dtype=torch.float64, device=device)
        self.Lc = torch.linalg.cholesky(Ac)
        self.nu, self.omega = presmooth, omega
        self.n_levels = len(ml.levels)

    def _cycle(self, l, b):
        import torch
        if l == len(self.A) - 1:
            return torch.cholesky_solve(b[:, None], self.Lc)[:, 0]
        A, Di, w = self.A[l], self.Dinv[l], self.omega
        x = w * Di * b
        for _ in range(self.nu - 1):
            x = x + w * Di * (b - torch.mv(A, x))
        x = x + torch.mv(self.P[l], self._cycle(l + 1, torch.mv(self.R[l], b - torch.mv(A, x))))
        for _ in range(self.nu):
            x = x + w * Di * (b - torch.mv(A, x))
        return x

    def __call__(self, r):
        return self._cycle(0, r)


def make_linear(solver, D, L, device):
    """Returns lin(vals, rhs, eta, first) -> (du, iterations, setup_seconds) for an iterative solver."""
    import scipy.sparse.linalg as spla
    import torch
    B = rigid_modes(D, L)
    state = {}

    def lin(vals, rhs, eta, first, t_end):
        t0 = time.perf_counter()
        if solver == "cg_jacobi_gpu":
            K = scipy_matrix(D, vals)
            A = torch_csr(K, device)
            dinv = torch.tensor(1.0 / K.diagonal(), dtype=torch.float64, device=device)
            ts = time.perf_counter() - t0
            x, k = pcg_torch(A, rhs, lambda r: dinv * r, eta, 20 * D.m, t_end)
            return x, k, ts
        if solver in ("cg_amg_gpu", "cg_amg_gpu_frozen"):
            K = scipy_matrix(D, vals)
            A = torch_csr(K, device)
            if solver == "cg_amg_gpu" or first or "amg" not in state:
                state["amg"] = AMGTorch(K, B, device)
            ts = time.perf_counter() - t0
            x, k = pcg_torch(A, rhs, state["amg"], eta, 2000, t_end)
            return x, k, ts
        K = scipy_matrix(D, vals)
        b = rhs.detach().cpu().numpy()
        it = [0]

        def cb(_):
            it[0] += 1
            if time.perf_counter() > t_end:
                raise LinearFailure("time cap")
        if solver == "cg_amg_cpu":
            import pyamg
            M = pyamg.smoothed_aggregation_solver(K, B=B, max_coarse=400).aspreconditioner(cycle="V")
            ts = time.perf_counter() - t0
            x, info = spla.cg(K, b, rtol=eta, maxiter=2000, M=M, callback=cb)
        elif solver == "gmres_ilu_cpu":
            ilu = spla.spilu(K.tocsc(), drop_tol=1e-4, fill_factor=10)
            M = spla.LinearOperator(K.shape, ilu.solve)
            ts = time.perf_counter() - t0
            x, info = spla.gmres(K, b, rtol=eta, restart=50, maxiter=40, M=M, callback=cb, callback_type="pr_norm")
        else:
            raise ValueError(solver)
        if info != 0:
            raise LinearFailure(f"{solver}: info {info} after {it[0]} iterations")
        return torch.tensor(x, dtype=torch.float64, device=rhs.device), it[0], ts
    return lin


def newton_iterative(D, L, solver, device, nsteps=1, tol=1e-10, max_iter=40):
    import torch
    lin = make_linear(solver, D, L, device)
    dev = device if solver.endswith("gpu") or solver.endswith("frozen") else "cpu"
    u = torch.zeros(D.m, dtype=torch.float64, device=dev)
    st = {"newton": 0, "linear_iterations": 0, "setup_s": 0.0}
    t_end = time.perf_counter() + TIME_CAP
    Dd = D if dev == D.device else None
    if Dd is None:
        raise ValueError("discretisation device does not match the solver")
    for s in range(1, nsteps + 1):
        r0 = None
        for it in range(max_iter + 1):
            R = D.residual(u, s / nsteps)
            nr = float(R.norm())
            r0 = nr if r0 is None else r0
            if it > 0 and nr <= tol * r0:
                break
            if it == max_iter or not np.isfinite(nr):
                raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}: {nr:.2e} / {r0:.2e}")
            eta = float(np.clip(0.1 * nr / r0, 1e-12, 1e-2))
            du, k, ts = lin(D.tangent_values(u), -R, eta, it == 0, t_end)
            st["newton"] += 1
            st["linear_iterations"] += k
            st["setup_s"] += ts
            a = 1.0
            for _ in range(20):
                if np.isfinite(float(D.residual(u + a * du, s / nsteps).norm())):
                    break
                a *= 0.5
            u = u + a * du
    return u, st


def solve(solver, p, L, device):
    """One sample, with the load-step fallback. Returns (level vector, stats, seconds)."""
    import torch
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    on_gpu = solver.endswith("gpu") or solver.endswith("frozen") or solver == "direct_gpu_cudss"
    dev = device if on_gpu else "cpu"
    sync()
    t0 = time.perf_counter()
    D = FF.Discretisation(p, L, dev)
    err = None
    for steps in (1, 2, 4, 8):
        try:
            if solver == "direct_gpu_cudss":
                uf, st = FF.solve_cudss(D, nsteps=steps)
                st = {"newton": sum(x["n_newton_iters"] for x in st)}
            elif solver == "direct_cpu_pardiso":
                uf = FF.newton_scipy(D, nsteps=steps, solver="pardiso")
                st = {}
            else:
                uf, st = newton_iterative(D, L, solver, dev, nsteps=steps)
            if torch.isfinite(uf).all():
                sync()
                st["load_steps"] = steps
                return FF.to_level_vector(D, L, uf), st, time.perf_counter() - t0
        except LinearFailure as e:                       # the linear solver failed: no point in more load steps
            raise
        except Exception as e:                           # noqa: BLE001
            err = e
    raise RuntimeError(f"no convergence with 8 load steps: {err}")


def check(cls, n=8, i=0):
    """All solvers on one sample, on the CPU (torch CPU for the 'gpu' variants), against PARDISO."""
    (p, L), = FF._levels(cls, n, [i])
    ref, _, t = solve("direct_cpu_pardiso", p, L, "cpu")
    print(f"{cls} n={n}: direct_cpu_pardiso {t:.2f}s")
    for s in SOLVERS[2:]:
        try:
            u, st, t = solve(s, p, L, "cpu")
            print(f"  {s:18s} {t:6.2f}s  rel.diff {np.linalg.norm(u - ref) / np.linalg.norm(ref):.1e}  {st}")
        except Exception as e:                           # noqa: BLE001
            print(f"  {s:18s} FAILED {type(e).__name__}: {str(e)[:100]}")


def bench(cls, device="cuda", levels=LEVELS, n_samples=3, solvers=SOLVERS, log=print):
    """Per-sample time of every solver at every level (sample 0 = warm-up, not timed), agreement with cuDSS."""
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"bench_{cls}.json")
    R = json.load(open(path)) if os.path.exists(path) else {"class": cls, "device": device, "rows": []}
    done = {(r["solver"], r["n"]) for r in R["rows"]}
    try:
        import torch
        R["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    except Exception:                                    # noqa: BLE001
        pass
    for n in levels:
        if all((s, n) in done for s in solvers):
            continue
        lv = FF._levels(cls, n, list(range(n_samples)))
        ref = []
        for p, L in lv:
            try:
                ref.append(solve("direct_gpu_cudss", p, L, device)[0])
            except Exception:                            # noqa: BLE001
                ref.append(None)
        for s in solvers:
            if (s, n) in done:
                continue
            ts, diffs, stats, fails = [], [], [], []
            for k, (p, L) in enumerate(lv):
                try:
                    u, st, t = solve(s, p, L, device)
                    if k > 0:
                        ts.append(t)
                        stats.append(st)
                    if ref[k] is not None:
                        diffs.append(float(np.linalg.norm(u - ref[k]) / np.linalg.norm(ref[k])))
                except Exception as e:                   # noqa: BLE001
                    fails.append(f"sample {k}: {type(e).__name__}: {str(e)[:90]}")
            row = {"solver": s, "n": n, "n_dof": int(FF.Discretisation(*lv[0], "cpu").m),
                   "seconds_per_sample": float(np.mean(ts)) if ts else None, "timed": len(ts),
                   "max_rel_diff_to_cudss": max(diffs) if diffs else None, "failures": fails[:3],
                   "newton_mean": float(np.mean([x.get("newton", np.nan) for x in stats])) if stats else None,
                   "linear_iterations_mean": float(np.mean([x.get("linear_iterations", np.nan) for x in stats]))
                   if stats and "linear_iterations" in stats[0] else None,
                   "setup_s_mean": float(np.mean([x.get("setup_s", np.nan) for x in stats]))
                   if stats and "setup_s" in stats[0] else None,
                   "load_steps_max": max(x.get("load_steps", 1) for x in stats) if stats else None}
            R["rows"].append(row)
            json.dump(R, open(path, "w"), indent=0)
            log(f"{cls} n={n} {s}: {row['seconds_per_sample']} s, diff {row['max_rel_diff_to_cudss']}, fails {len(fails)}")
    return R


def compact():
    for f in sorted(glob.glob(os.path.join(OUT, "bench_*.json"))):
        R = json.load(open(f))
        for r in R["rows"]:
            s = r["seconds_per_sample"]
            print("S", R["class"], r["solver"], r["n"], f"{s:.4g}" if s else "-",
                  f"{r['max_rel_diff_to_cudss']:.1e}" if r["max_rel_diff_to_cudss"] is not None else "-",
                  r["timed"], r.get("newton_mean"), r.get("linear_iterations_mean"),
                  f"{r['setup_s_mean']:.3g}" if r.get("setup_s_mean") is not None else "-", r.get("load_steps_max"),
                  "|".join(r["failures"])[:200], R.get("gpu", ""))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cls", nargs="?")
    ap.add_argument("level", nargs="?", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.cls, a.level)
    elif a.cmd == "bench":
        bench(a.cls, a.device)
    else:
        compact()
