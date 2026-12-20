"""Round W (19-20 Dec 2026): NVIDIA Warp (warp.fem, version 1.4.2: the newest that runs on the cluster's glibc) as a GPU-native FEM implementation for the platform problems,
against the optimised solver (reply of 5 Dec, point 3: "systematically search ... available software for the most
efficient GPU-native FEM implementations"; the survey of 16 Dec listed Warp as the candidate for the next round).

The same problem as fem_fast: P2 triangles on the platform's mesh of the level (isoparametric through Warp's
deformed geometry: a P2 position field with the mesh's node coordinates), compressible neo-Hookean (plane
strain, the residual P(F) : grad v and its exact tangent written as Warp integrands), order-6 quadrature, the
mesh's clamped/symmetry DOFs and consistent nodal loads mapped node by node. Newton from the full load with the
2, 4, 8 load-step fallback. Linear solves with Warp's own solvers on the device: CG with a diagonal (Jacobi)
preconditioner, inexact Newton (eta = clip(0.1 |R|/|R0|, 1e-7, 1e-2)), so the Warp-native path is
assembly + iterative solve. Warp's geometry and integrands are single precision (float32, accumulation in
float64), so agreement with the double-precision solver is expected near 1e-6, not 1e-10.

Measured per sample: total solve time (setup of geometry, spaces and maps included), Warp's tangent-assembly
time per Newton iteration against fem_fast's tangent assembly on the same device, and the difference of the
solution to fem_fast's (cuDSS on the GPU, PARDISO on the CPU).

    python -m omar_pfem.verification_agent.warp_fem check <class> [level]          (CPU)
    python -m omar_pfem.verification_agent.warp_fem bench <class> --device cuda
    python -m omar_pfem.verification_agent.warp_fem compact
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from omar_pfem.verification_agent import fem_fast as FF

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "warp_runs")
LEVELS = (2, 4, 8, 16, 32, 64)
TIME_CAP = 300.0          # s per sample: higher levels of the class are skipped once a level exceeds it
_K = {}


def _kernels():
    """Warp integrands (built once)."""
    if _K:
        return _K
    import warp as wp
    import warp.fem as fem

    @wp.func
    def pk1(F: wp.mat22, mu: float, lam: float):
        J = wp.determinant(F)
        Fit = wp.transpose(wp.inverse(F))
        return mu * (F - Fit) + lam * wp.log(J) * Fit

    @fem.integrand
    def residual_form(s: fem.Sample, v: fem.Field, u_cur: fem.Field, mu: float, lam: float):
        F = wp.identity(n=2, dtype=float) + fem.grad(u_cur, s)
        return wp.ddot(pk1(F, mu, lam), fem.grad(v, s))

    @fem.integrand
    def tangent_form(s: fem.Sample, u: fem.Field, v: fem.Field, u_cur: fem.Field, mu: float, lam: float):
        F = wp.identity(n=2, dtype=float) + fem.grad(u_cur, s)
        J = wp.determinant(F)
        Fi = wp.inverse(F)
        Fit = wp.transpose(Fi)
        G = fem.grad(u, s)
        dP = mu * G + (mu - lam * wp.log(J)) * (Fit * wp.transpose(G) * Fit) + lam * wp.trace(Fi * G) * Fit
        return wp.ddot(dP, fem.grad(v, s))

    @fem.integrand
    def jacobian_ok(s: fem.Sample, u_cur: fem.Field):
        F = wp.identity(n=2, dtype=float) + fem.grad(u_cur, s)
        return wp.min(wp.determinant(F), 0.0)

    _K.update(residual=residual_form, tangent=tangent_form, jac=jacobian_ok)
    return _K


class WarpProblem:
    """One sample of one level on a Warp device."""

    def __init__(self, prob, L, device="cpu"):
        import warp as wp
        import warp.fem as fem
        from scipy.spatial import cKDTree
        wp.init()
        self.device = device
        self.mu, self.lam = float(prob.mu), float(prob.lame)
        nodes, E = L["nodes"], L["elements"]
        with wp.ScopedDevice(device):
            verts = np.unique(E[:, :3])
            vmap = -np.ones(len(nodes), int)
            vmap[verts] = np.arange(len(verts))
            tri = vmap[E[:, :3]].astype(np.int32)
            self.geo0 = fem.Trimesh2D(tri_vertex_indices=wp.array(tri, dtype=int),
                                      positions=wp.array(nodes[verts].astype(np.float32), dtype=wp.vec2))
            space0 = fem.make_polynomial_space(self.geo0, degree=2, dtype=wp.vec2)
            # warp node <-> mesh node: vertices directly; edge nodes through the straight midpoints of the edges
            wpos = space0.node_positions().numpy()
            tree = cKDTree(wpos)
            w2m = -np.ones(len(wpos), int)
            w2m[np.arange(len(verts))] = verts
            for a, b, m in ((0, 1, 3), (1, 2, 4), (0, 2, 5)):
                mid = 0.5 * (nodes[E[:, a]] + nodes[E[:, b]])
                d, k = tree.query(mid)
                w2m[k] = E[:, m]
            if (w2m < 0).any():
                raise RuntimeError("node map incomplete")
            self.w2m = w2m
            pos_field = space0.make_field()
            pos_field.dof_values = wp.array(nodes[w2m].astype(np.float32), dtype=wp.vec2)
            self.geo = pos_field.make_deformed_geometry(relative=False)
            self.space = fem.make_polynomial_space(self.geo, degree=2, dtype=wp.vec2)
            self.domain = fem.Cells(geometry=self.geo)
            self.quad = fem.RegularQuadrature(self.domain, order=6)
            self.u = self.space.make_field()
            self.u_test = fem.make_test(space=self.space, domain=self.domain)
            self.u_trial = fem.make_trial(space=self.space, domain=self.domain)
            fixed = L["fixed"].reshape(-1, 2)[w2m]                       # (n_warp_nodes, 2) booleans
            self.free_mask = (~fixed).astype(np.float64)
            self.fext = L["forces"].reshape(-1, 2)[w2m]
            self.n = len(w2m)
            # projector: 1 on fixed components (diagonal 2x2 blocks)
            P = np.zeros((self.n, 2, 2))
            P[:, 0, 0], P[:, 1, 1] = fixed[:, 0], fixed[:, 1]
            from warp.sparse import bsr_diag
            self.proj = bsr_diag(wp.array(P, dtype=wp.mat22d))

    def to_mesh_vector(self, U):
        out = np.zeros((len(self.w2m), 2))
        out[:] = U
        full = np.zeros_like(self.fext)
        full[:] = out
        u = np.zeros((self.w2m.max() + 1, 2))
        u[self.w2m] = full
        return u

    def residual(self, scale):
        import warp as wp
        import warp.fem as fem
        K = _kernels()
        r = fem.integrate(K["residual"], quadrature=self.quad, fields={"v": self.u_test, "u_cur": self.u},
                          values={"mu": self.mu, "lam": self.lam}, output_dtype=wp.vec2d).numpy()
        return (r - scale * self.fext) * self.free_mask

    def tangent(self):
        import warp as wp
        import warp.fem as fem
        K = _kernels()
        return fem.integrate(K["tangent"], quadrature=self.quad,
                             fields={"u": self.u_trial, "v": self.u_test, "u_cur": self.u},
                             values={"mu": self.mu, "lam": self.lam}, output_dtype=wp.float64)

    def min_jacobian(self):
        import warp.fem as fem
        return float(fem.integrate(_kernels()["jac"], quadrature=self.quad, fields={"u_cur": self.u}))


def newton_warp(W, nsteps=1, tol=1e-6, max_iter=40):
    """Newton with Warp assembly and Warp's CG (Jacobi). Tolerance 1e-6 on the residual: float32 integrands."""
    import warp as wp
    import warp.fem as fem
    from warp.optim.linear import cg, preconditioner
    st = {"newton": 0, "cg": 0, "t_tangent": 0.0}
    with wp.ScopedDevice(W.device):
        U = np.zeros((W.n, 2))
        for s in range(1, nsteps + 1):
            r0 = None
            step_rel = np.inf
            for it in range(max_iter + 1):
                W.u.dof_values = wp.array(U.astype(np.float32), dtype=wp.vec2)
                R = W.residual(s / nsteps)
                nr = float(np.linalg.norm(R))
                r0 = nr if r0 is None else r0
                if os.environ.get("WARP_DEBUG"):
                    print(f"  it {it} |R|/R0 {nr / r0:.2e} step {step_rel:.1e}")
                # float32 floor: the residual of the single-precision integrands stagnates at 1e-4..3e-3 r0 (rounding
                # noise; largest at re-entrant corners), so the step criterion (relative Newton step below 1e-6, the
                # float32 resolution of U) also ends the step, with |R| <= 1e-2 r0 as a sanity bound
                if it > 0 and (nr <= tol * r0 or (step_rel <= 1e-6 and nr <= 1e-2 * r0)):
                    break
                if it == max_iter or not np.isfinite(nr):
                    raise RuntimeError(f"Newton not converged in load step {s}/{nsteps}: {nr:.2e} / {r0:.2e}")
                wp.synchronize_device()
                t0 = time.perf_counter()
                A = W.tangent()
                wp.synchronize_device()
                st["t_tangent"] += time.perf_counter() - t0
                b = wp.array(-R, dtype=wp.vec2d)
                fem.project_linear_system(A, b, W.proj, normalize_projector=False)
                x = wp.zeros_like(b)
                eta = float(np.clip(0.1 * nr / r0, 1e-7, 1e-2))
                M = preconditioner(A, ptype="diag")
                k, _, _ = cg(A, b, x, tol=eta * float(np.linalg.norm(R)), maxiter=min(40 * W.n, 50000), M=M)
                st["newton"] += 1
                st["cg"] += int(k)
                dU = x.numpy()
                a = 1.0
                for _ in range(20):
                    W.u.dof_values = wp.array((U + a * dU).astype(np.float32), dtype=wp.vec2)
                    if W.min_jacobian() == 0.0 and np.isfinite(float(np.linalg.norm(W.residual(s / nsteps)))):
                        break
                    a *= 0.5
                U = U + a * dU
                step_rel = a * float(np.linalg.norm(dU)) / max(float(np.linalg.norm(U)), 1e-30)
    return U, st


def solve(p, L, device):
    import warp as wp
    t0 = time.perf_counter()
    W = WarpProblem(p, L, device)
    err = None
    for steps in (1, 2, 4, 8):
        try:
            U, st = newton_warp(W, nsteps=steps)
            wp.synchronize_device(device)
            st["load_steps"] = steps
            u = W.to_mesh_vector(U)
            out = np.zeros(L["fext"].size)
            out[L["vmap"][:, 0]] = u[:, 0]
            out[L["vmap"][:, 1]] = u[:, 1]
            return out, st, time.perf_counter() - t0
        except Exception as e:                           # noqa: BLE001
            err = e
    raise RuntimeError(f"no convergence with 8 load steps: {err}")


def fem_fast_tangent_time(p, L, device, reps=5):
    """fem_fast's tangent-value assembly on the same device and mesh (for the assembly comparison)."""
    import torch
    D = FF.Discretisation(p, L, device)
    u = torch.zeros(D.m, dtype=torch.float64, device=device)
    sync = torch.cuda.synchronize if str(device).startswith("cuda") else (lambda: None)
    D.tangent_values(u)
    sync()
    t0 = time.perf_counter()
    for _ in range(reps):
        D.tangent_values(u)
    sync()
    return (time.perf_counter() - t0) / reps


def check(cls, n=4, i=0):
    from omar_pfem.verification_agent import fem_iter as FI
    (p, L), = FF._levels(cls, n, [i])
    ref, _, t_ref = FI.solve("direct_cpu_pardiso", p, L, "cpu")
    u, st, t = solve(p, L, "cpu")
    print(f"{cls} n={n}: warp {t:.2f}s {st}; rel.diff to PARDISO {np.linalg.norm(u - ref) / np.linalg.norm(ref):.1e}; "
          f"warp tangent {st['t_tangent'] / max(st['newton'], 1) * 1e3:.1f} ms/it, fem_fast tangent "
          f"{fem_fast_tangent_time(p, L, 'cpu') * 1e3:.1f} ms")


def bench(cls, device="cuda", levels=LEVELS, n_samples=3, log=print, out=None):
    from omar_pfem.verification_agent import fem_iter as FI
    import warp as wp
    out = out or OUT
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"bench_{cls}.json")
    R = json.load(open(path)) if os.path.exists(path) else {"class": cls, "rows": []}
    done = {r["n"] for r in R["rows"]}
    wp.init()
    R["warp"] = wp.__version__
    for n in levels:
        if n in done:
            continue
        if any((r.get("seconds_per_sample") or 0) > TIME_CAP for r in R["rows"]):
            R["rows"].append({"n": n, "skipped": f"time cap {TIME_CAP:.0f} s per sample exceeded at a lower level",
                              "timed": 0, "failures": []})
            json.dump(R, open(path, "w"), indent=0)
            continue
        lv = FF._levels(cls, n, list(range(n_samples)))
        ts, diffs, stats, fails, t_ff, t_cu = [], [], [], [], [], []
        for k, (p, L) in enumerate(lv):
            try:
                ref, _, tc = FI.solve("direct_gpu_cudss" if str(device).startswith("cuda") else "direct_cpu_pardiso", p, L, device)
                u, st, t = solve(p, L, device)
                if k > 0:
                    ts.append(t)
                    t_cu.append(tc)
                    stats.append(st)
                    t_ff.append(fem_fast_tangent_time(p, L, device))
                diffs.append(float(np.linalg.norm(u - ref) / np.linalg.norm(ref)))
            except Exception as e:                       # noqa: BLE001
                fails.append(f"sample {k}: {type(e).__name__}: {str(e)[:90]}")
        row = {"n": n, "n_dof": int(FF.Discretisation(*lv[0], "cpu").m), "seconds_per_sample": float(np.mean(ts)) if ts else None,
               "cudss_seconds_per_sample": float(np.mean(t_cu)) if t_cu else None,
               "max_rel_diff_to_cudss": max(diffs) if diffs else None, "failures": fails[:3], "timed": len(ts),
               "warp_tangent_ms_per_iteration": float(np.mean([s["t_tangent"] / max(s["newton"], 1) for s in stats])) * 1e3 if stats else None,
               "fem_fast_tangent_ms": float(np.mean(t_ff)) * 1e3 if t_ff else None,
               "newton_mean": float(np.mean([s["newton"] for s in stats])) if stats else None,
               "cg_mean": float(np.mean([s["cg"] for s in stats])) if stats else None}
        R["rows"].append(row)
        json.dump(R, open(path, "w"), indent=0)
        log(f"{cls} n={n}: warp {row['seconds_per_sample']} s vs cuDSS {row['cudss_seconds_per_sample']} s; diff {row['max_rel_diff_to_cudss']}")
    return R


def compact():
    for f in sorted(glob.glob(os.path.join(OUT, "bench_*.json"))):
        R = json.load(open(f))
        for r in R["rows"]:
            if "skipped" in r:
                print("W", R["class"], r["n"], "skipped", r["skipped"])
                continue
            g = lambda k, fmt="{:.4g}": fmt.format(r[k]) if r.get(k) is not None else "-"
            print("W", R["class"], r["n"], r["n_dof"], g("seconds_per_sample"), g("cudss_seconds_per_sample"),
                  g("max_rel_diff_to_cudss", "{:.1e}"), g("warp_tangent_ms_per_iteration"), g("fem_fast_tangent_ms"),
                  g("newton_mean"), g("cg_mean"), r["timed"], "|".join(r["failures"])[:150].replace(" ", "_") or "-",
                  R.get("warp", ""))


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("cls", nargs="?")
    ap.add_argument("level", nargs="?", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.cmd == "check":
        check(a.cls, a.level)
    elif a.cmd == "bench":
        bench(a.cls, a.device)
    else:
        compact()
