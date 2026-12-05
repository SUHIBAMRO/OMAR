"""Efficient CPU finite-element baseline for B1/B2 (prepared 5 Dec 2026 for the revision of CAS-D-26-02380,
Part C item 16: the native CPU reference solver of Table 1 spends 25-62 s per sample on the N = 21 mesh,
almost all of it in a Python element loop).

Same problem, same discretisation, same answer as the reference solver: the material parameters, the
external force vector and the boundary conditions are built by exactly the functions the validated GPU
solver uses (gpu_fem_solver.precompute_element_params_B1/B2, assemble_fext_B1/B2_numpy), which reproduce the
CPU reference solver to round-off; Q4 elements, 2x2 Gauss quadrature, 10 load steps, Newton tolerance 1e-7 on
the free-DOF residual norm, at most 30 iterations per step. What changes is only how the work is done:

  * element residuals and 8x8 element tangents for all elements at once (torch.func grad/hessian, vmap over
    elements, exact derivatives of the element energy);
  * sparse assembly with a precomputed pattern (one bincount per Newton iteration);
  * sparse direct solve with PARDISO (pypardiso) when available, otherwise SciPy's SuperLU.

    python -m omar_pfem.efficient_cpu_fem --n_repeats 5 --out_json efficient_cpu_fem_result.json
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import scipy
import scipy.sparse as sp
import torch
from torch.func import grad, hessian, vmap
from scipy.sparse.linalg import splu

from omar_pfem.materials_torch import get_material_fns as get_material_fns_torch
from omar_pfem.train_B1 import shape_Q4_torch

CASES = [("B1", "neo_hookean"), ("B1", "mooney_rivlin"), ("B1", "arruda_boyce"),
         ("B2", "neo_hookean"), ("B2", "mooney_rivlin"), ("B2", "arruda_boyce")]

try:
    import pypardiso
    LINEAR_SOLVER = "PARDISO (pypardiso)"

    def _spsolve(A, b):
        return pypardiso.spsolve(A, b)
except Exception:                                    # pragma: no cover
    from scipy.sparse.linalg import spsolve as _scipy_spsolve
    LINEAR_SOLVER = "SciPy SuperLU (spsolve)"

    def _spsolve(A, b):
        return _scipy_spsolve(A, b)


def build_case(geometry, material, N, seed):
    """Mesh, per-element material parameters, external forces and free DOFs, exactly as run_gpu_case."""
    from omar_pfem.gpu_fem_solver import (precompute_element_params_B1, precompute_element_params_B2,
                                          assemble_fext_B1_numpy, assemble_fext_B2_numpy)
    if geometry == "B1":
        from omar_pfem.data.data_generate_B1 import generate_grid_Q4, generate_random_sample_spatial
        Lx = Ly = 1.0
        nodes, elements = generate_grid_Q4(Lx, Ly, N, N)
        E_i, nu_i, ty_i, *_ = generate_random_sample_spatial(Lx, Ly, N, N, seed=seed)
        fields = (E_i, nu_i, ty_i)
        bottom = np.where(nodes[:, 1] < 1e-12)[0]
        fixed = np.concatenate([2 * bottom, 2 * bottom + 1])

        def setup():
            return (precompute_element_params_B1(nodes, elements, E_i, nu_i, material),
                    assemble_fext_B1_numpy(nodes, elements, Ly, ty_i))
    else:
        from omar_pfem.data.data_generate_B2 import generate_grid_Q4_ring, generate_random_sample_ring
        R_in, R_out = 1.0, 2.0
        nodes, elements = generate_grid_Q4_ring(R_in, R_out, N, N)
        E_i, nu_i, p_i, *_ = generate_random_sample_ring(R_in, R_out, N, N, seed=seed)
        fields = (E_i, nu_i, p_i)
        th0 = np.where(np.abs(nodes[:, 1]) < 1e-9)[0]
        th90 = np.where(np.abs(nodes[:, 0]) < 1e-9)[0]
        fixed = np.concatenate([2 * th0 + 1, 2 * th90])

        def setup():
            return (precompute_element_params_B2(nodes, elements, E_i, nu_i, material),
                    assemble_fext_B2_numpy(nodes, elements, R_in, p_i))
    ndof = 2 * len(nodes)
    free = np.setdiff1d(np.arange(ndof), fixed)
    bc = (bottom,) if geometry == "B1" else (th0, th90)
    return {"nodes": np.asarray(nodes, dtype=np.float64), "elements": np.asarray(elements), "setup": setup,
            "free": free, "ndof": ndof, "fields": fields, "geometry": geometry, "bc": bc}


def make_element_kernels(material, Xe, params, dtype=torch.float64):
    """Element residuals (Q,8) and tangents (Q,8,8) of all elements at once. The first Piola-Kirchhoff stress
    P = dpsi/dF and the tangent A = d2psi/dF2 come from exact automatic differentiation of the SAME energy
    density functions (materials_torch) at every Gauss point; the element quantities follow from the standard
    Total-Lagrangian contractions r_ai = sum_g P_ij dN_aj detJ, k_aibk = sum_g A_ijkl dN_aj dN_bl detJ, with the
    same 2x2 quadrature, the same detJ clamp and the same per-point parameters as gpu_fem_solver."""
    psi_fn, _ = get_material_fns_torch(material)
    g = 1.0 / np.sqrt(3.0)
    gps = [(-g, -g), (g, -g), (g, g), (-g, g)]
    Q = Xe.shape[0]
    dNdX, dets = [], []
    for xi, eta in gps:
        dN = shape_Q4_torch(torch.tensor(xi, dtype=dtype), torch.tensor(eta, dtype=dtype), "cpu", dtype)[1]
        J0 = torch.einsum("qai,aj->qij", Xe, dN)
        det = torch.clamp(J0[:, 0, 0] * J0[:, 1, 1] - J0[:, 0, 1] * J0[:, 1, 0], min=1e-12)
        inv = torch.stack([torch.stack([J0[:, 1, 1], -J0[:, 0, 1]], -1),
                           torch.stack([-J0[:, 1, 0], J0[:, 0, 0]], -1)], -2) / det[:, None, None]
        dNdX.append(torch.einsum("aj,qjk->qak", dN, inv))
        dets.append(det)
    dNdX = torch.stack(dNdX, 1)                       # (Q,4gp,4nodes,2)
    dets = torch.stack(dets, 1)                       # (Q,4gp)
    gp_params = tuple((p if p.dim() == 2 else p[:, None].expand(Q, 4)).reshape(-1) for p in params)

    def psi_point(Fflat, *pp):
        return psi_fn(Fflat.reshape(1, 2, 2), *(x.reshape(1) for x in pp), dtype=dtype)[0]

    dpsi = vmap(grad(psi_point))
    d2psi = vmap(hessian(psi_point))
    eye = torch.eye(2, dtype=dtype)

    def kernels(ue, need_tangent):
        F = eye + torch.einsum("qai,qgaj->qgij", ue, dNdX)            # (Q,4,2,2)
        Ff = F.reshape(-1, 4)
        P = dpsi(Ff, *gp_params).reshape(Q, 4, 2, 2)
        re = torch.einsum("qgij,qgaj,qg->qai", P, dNdX, dets).reshape(Q, 8)
        if not need_tangent:
            return re, None
        A = d2psi(Ff, *gp_params).reshape(Q, 4, 2, 2, 2, 2)
        ke = torch.einsum("qgijkl,qgaj,qgbl,qg->qaibk", A, dNdX, dNdX, dets).reshape(Q, 8, 8)
        return re, ke

    return kernels


SOLVERS = {"superlu": lambda A, b: splu(A.tocsc()).solve(b), "pardiso": lambda A, b: _spsolve(A.tocsr(), b)}


def solve_sparse(case, material, nsteps=10, newton_max=30, tol=1e-7, solver="superlu"):
    prof = {"t_setup_s": 0.0, "t_assembly_s": 0.0, "t_solve_s": 0.0, "n_newton_iters_total": 0}
    t0 = time.perf_counter()
    params_np, fext = case["setup"]()
    nodes, elements, free, ndof = case["nodes"], case["elements"], case["free"], case["ndof"]
    params = tuple(torch.tensor(p, dtype=torch.float64) for p in params_np)
    Xe = torch.tensor(nodes[elements], dtype=torch.float64)                       # (Q,4,2)
    edofs = np.stack([2 * elements, 2 * elements + 1], axis=2).reshape(len(elements), 8)
    rows = np.repeat(edofs, 8, axis=1).ravel()
    cols = np.tile(edofs, (1, 8)).ravel()
    pattern = sp.csr_matrix((np.ones(rows.size), (rows, cols)), shape=(ndof, ndof))
    pattern.sum_duplicates()
    pattern.sort_indices()
    # position of every (row, col) contribution inside pattern.data
    key = rows.astype(np.int64) * ndof + cols
    pk = np.repeat(np.arange(ndof), np.diff(pattern.indptr)).astype(np.int64) * ndof + pattern.indices
    pos = np.searchsorted(pk, key)
    free_mask = np.zeros(ndof, dtype=bool)
    free_mask[free] = True
    kernels = make_element_kernels(material, Xe, params)
    prof["t_setup_s"] = time.perf_counter() - t0

    u = np.zeros(ndof)
    for step in range(1, nsteps + 1):
        f_step = (step / nsteps) * fext
        for _ in range(newton_max):
            t1 = time.perf_counter()
            ue = torch.tensor(u[edofs], dtype=torch.float64).reshape(-1, 4, 2)          # (Q,4,2)
            re = kernels(ue, False)[0].numpy()
            fint = np.bincount(edofs.ravel(), weights=re.ravel(), minlength=ndof)
            R = (fint - f_step)[free]
            prof["n_newton_iters_total"] += 1
            converged = np.linalg.norm(R) < tol
            if not converged:
                ke = kernels(ue, True)[1].numpy()
                data = np.bincount(pos, weights=ke.ravel(), minlength=pattern.nnz)
                K = sp.csr_matrix((data, pattern.indices, pattern.indptr), shape=(ndof, ndof))[free][:, free]
            prof["t_assembly_s"] += time.perf_counter() - t1
            if converged:
                break
            t2 = time.perf_counter()
            du = SOLVERS[solver](K, -R)
            prof["t_solve_s"] += time.perf_counter() - t2
            u[free] += du
    prof["t_total_s"] = time.perf_counter() - t0
    prof["linear_solver"] = solver
    return u.reshape(-1, 2), prof


def reference_dense(case, material):
    """The validated vectorised solver (dense Hessian; agrees with the CPU reference solver to ~1e-13)."""
    from omar_pfem.gpu_fem_solver import solve_batch_gpu_newton_B1, solve_batch_gpu_newton_B2
    params_np, fext = case["setup"]()
    dev, dt = torch.device("cpu"), torch.float64
    ep = tuple(torch.tensor(p, dtype=dt).unsqueeze(0) for p in params_np)
    xy = torch.tensor(case["nodes"], dtype=dt)
    quad = torch.tensor(case["elements"], dtype=torch.long)
    fx = torch.tensor(fext, dtype=dt).unsqueeze(0)
    bc = [torch.tensor(x, dtype=torch.long) for x in case["bc"]]
    if case["geometry"] == "B1":
        u = solve_batch_gpu_newton_B1(xy, quad, bc[0], ep, fx, material=material, device=dev, dtype=dt)
    else:
        u = solve_batch_gpu_newton_B2(xy, quad, bc[0], bc[1], ep, fx, material=material, device=dev, dtype=dt)
    return u[0].numpy()


def original_cpu_solver(geometry, material, N, seed):
    """The reference solver of Table 1, timed the same way as fem_cost_breakdown.run_cpu_case."""
    prof = {}
    if geometry == "B1":
        from omar_pfem.data.data_generate_B1 import (generate_grid_Q4, generate_random_sample_spatial,
                                                     solve_hyperelastic_TL_spatial)
        nodes, elements = generate_grid_Q4(1.0, 1.0, N, N)
        E_i, nu_i, ty_i, *_ = generate_random_sample_spatial(1.0, 1.0, N, N, seed=seed)
        t0 = time.perf_counter()
        out = solve_hyperelastic_TL_spatial(nodes, elements, E_i, nu_i, ty_i, 1.0, nsteps=10, newton_max=30,
                                            tol=1e-7, material=material, profile=prof)
    else:
        from omar_pfem.data.data_generate_B2 import (generate_grid_Q4_ring, generate_random_sample_ring,
                                                     solve_hyperelastic_TL_ring)
        nodes, elements = generate_grid_Q4_ring(1.0, 2.0, N, N)
        E_i, nu_i, p_i, *_ = generate_random_sample_ring(1.0, 2.0, N, N, seed=seed)
        t0 = time.perf_counter()
        out = solve_hyperelastic_TL_ring(nodes, elements, E_i, nu_i, p_i, 1.0, nsteps=10, newton_max=30,
                                         tol=1e-7, material=material, profile=prof)
    prof["t_total_s"] = time.perf_counter() - t0
    u = out[0] if isinstance(out, tuple) else out
    return np.asarray(u).reshape(-1, 2), prof


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--N", type=int, default=21)
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--skip_original", action="store_true")
    ap.add_argument("--cases", nargs="*", default=None, help="e.g. B1:neo_hookean")
    ap.add_argument("--out_json", default="efficient_cpu_fem_result.json")
    a = ap.parse_args()
    cases = CASES if not a.cases else [tuple(c.split(":")) for c in a.cases]
    env = {"cpu": platform.processor() or platform.machine(), "logical_cpus": os.cpu_count(),
           "torch_threads": torch.get_num_threads(), "numpy": np.__version__, "scipy": scipy.__version__,
           "torch": torch.__version__, "linear_solver": LINEAR_SOLVER}
    try:
        env["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    print(json.dumps(env), flush=True)
    out = {"environment": env, "N": a.N, "n_repeats": a.n_repeats, "cases": {}}
    if os.path.exists(a.out_json):
        out = json.load(open(a.out_json))
    for geo, mat in cases:
        tag = f"{geo}x{mat}"
        if tag in out["cases"]:
            continue
        rec = {"efficient": [], "original": [], "check": None}
        warm = build_case(geo, mat, a.N, seed=999_000)
        solve_sparse(warm, mat)                                   # untimed warm-up (torch.func tracing)
        if LINEAR_SOLVER.startswith("PARDISO"):
            solve_sparse(warm, mat, solver="pardiso")
        for r in range(a.n_repeats):
            seed = 1000 * r + 1                                   # the seeds of Table 1's measurement
            case = build_case(geo, mat, a.N, seed)
            u_eff, prof = solve_sparse(case, mat, solver="superlu")
            rec["efficient"].append(prof)
            if LINEAR_SOLVER.startswith("PARDISO"):
                u_p, prof_p = solve_sparse(case, mat, solver="pardiso")
                rec.setdefault("efficient_pardiso", []).append(prof_p)
            if r == 0:
                u_ref = reference_dense(case, mat)
                rec["check"] = {"rel_diff_vs_validated_dense_solver": float(np.linalg.norm(u_eff - u_ref) / np.linalg.norm(u_ref))}
            if not a.skip_original:
                u_o, prof_o = original_cpu_solver(geo, mat, a.N, seed)
                rec["original"].append(prof_o)
                if r == 0:
                    rec["check"]["rel_diff_vs_original_cpu_solver"] = float(np.linalg.norm(u_eff - u_o) / np.linalg.norm(u_o))
        med = lambda L, k: float(np.median([x[k] for x in L])) if L else None
        rec["median_efficient_total_s"] = med(rec["efficient"], "t_total_s")
        rec["median_efficient_pardiso_total_s"] = med(rec.get("efficient_pardiso", []), "t_total_s")
        rec["median_original_total_s"] = med(rec["original"], "t_total_s")
        rec["median_newton_iters"] = med(rec["efficient"], "n_newton_iters_total")
        out["cases"][tag] = rec
        json.dump(out, open(a.out_json, "w"), indent=1)
        print(f"CPU {tag} efficient {rec['median_efficient_total_s']:.4f} s (PARDISO {rec['median_efficient_pardiso_total_s']}) original "
              f"{rec['median_original_total_s'] if rec['median_original_total_s'] is None else round(rec['median_original_total_s'], 3)} s  "
              f"iters {rec['median_newton_iters']:.0f}  check {json.dumps(rec['check'])}", flush=True)


if __name__ == "__main__":
    main()
