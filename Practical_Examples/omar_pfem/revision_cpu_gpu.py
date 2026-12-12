"""Fastest CPU and fastest GPU finite-element implementations on identical problems and meshes (11 Dec 2026).

Requested by Professor Rabczuk (reply of 11 Dec 2026, point a). Pre-registration:
revision_results/cpu_gpu_preregistration.json (frozen before this script). Timing only; no training.

Part A -- the six B1/B2 x material problems of Tables 13, 21 and A.1-A.4, meshes N = 13, 17, 21, the seeds of
Table 1 (1000 r + 1), 10 load steps, Newton tolerance 1e-7, at most 30 iterations per step:
  * efficient CPU solver (omar_pfem.efficient_cpu_fem): one sample at a time with all allocated cores
    (SuperLU and PARDISO), and throughput with P single-threaded worker processes solving samples in parallel;
  * GPU batched Newton solver of Table A.1 (fem_cost_breakdown.run_gpu_case) at bs = 1 and bs = 128;
  * agreement of the efficient CPU and GPU solutions on the first sample.

Part B -- the B1 Neo-Hookean problem of Section 6.4 (high_dof_convergence_study.build_mesh_and_bcs, Q4) at
N = 401, 701, 1001, 1401:
  * GPU: assembled-direct cuDSS solver with analysis reuse and symmetric storage (the configuration of the
    manuscript's 23.68 s), re-timed here;
  * CPU: the SAME algorithm -- same residual, same sparse Jacobian builder (symmetric_bc=True), same single
    full-load Newton with the same Armijo line search and convergence test (1e-8 relative, 1e-12 absolute, at most
    30 iterations) -- with MKL PARDISO (real symmetric indefinite, upper triangle; ANALYSIS once, FACTORIZATION +
    SOLVE every iteration), all allocated cores;
  * agreement of the two solutions.

    python -m omar_pfem.revision_cpu_gpu --part A --out_json OUT/cpu_gpu_A.json
    python -m omar_pfem.revision_cpu_gpu --part B --out_json OUT/cpu_gpu_B.json
"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import time

import numpy as np
import scipy.sparse as sp
import torch

CASES = [("B1", "neo_hookean"), ("B1", "mooney_rivlin"), ("B1", "arruda_boyce"),
         ("B2", "neo_hookean"), ("B2", "mooney_rivlin"), ("B2", "arruda_boyce")]


def n_cores():
    """Cores allocated to the job: LSF's LSB_DJOB_NUMPROC when set, else the process affinity."""
    if os.environ.get("LSB_DJOB_NUMPROC"):
        return int(os.environ["LSB_DJOB_NUMPROC"])
    try:
        return len(os.sched_getaffinity(0))
    except Exception:
        return os.cpu_count()


def environment(device):
    env = {"cpu": platform.processor() or platform.machine(), "cores_allocated": n_cores(),
           "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
           "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS")}
    try:
        env["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    env["gpu"] = torch.cuda.get_device_name(0) if device.type == "cuda" else None
    return env


def save(out, path):
    tmp = path + ".tmp"
    json.dump(out, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


# ------------------------------------------------------------------ part A: worker processes for CPU throughput
_W = {}


def _init_worker(geo, mat, N, barrier):
    torch.set_num_threads(1)
    from omar_pfem.efficient_cpu_fem import build_case, solve_sparse
    _W.update(geo=geo, mat=mat, N=N, build_case=build_case, solve_sparse=solve_sparse)
    solve_sparse(build_case(geo, mat, N, seed=999_000), mat, solver="superlu")      # untimed warm-up
    barrier.wait()


def _solve_seed(seed):
    case = _W["build_case"](_W["geo"], _W["mat"], _W["N"], seed)
    _W["solve_sparse"](case, _W["mat"], solver="superlu")
    return seed


def cpu_throughput(geo, mat, N, workers, per_worker):
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(workers + 1)
    keep = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    os.environ.update({k: "1" for k in keep})                # single-threaded workers (inherited at spawn)
    try:
        pool = ctx.Pool(workers, initializer=_init_worker, initargs=(geo, mat, N, barrier))
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    with pool:
        barrier.wait()                                   # every worker has finished its warm-up
        seeds = [50_000 + i for i in range(workers * per_worker)]
        t0 = time.perf_counter()
        pool.map(_solve_seed, seeds, chunksize=1)
        wall = time.perf_counter() - t0
    return {"workers": workers, "samples": len(seeds), "wall_s": wall, "per_sample_s": wall / len(seeds)}


def part_a(a, device, out):
    from omar_pfem.efficient_cpu_fem import build_case, solve_sparse, LINEAR_SOLVER
    from omar_pfem.fem_cost_breakdown import run_gpu_case
    out.setdefault("cases", {})
    out["efficient_cpu_linear_solver_available"] = LINEAR_SOLVER
    for geo, mat in CASES:
        for N in a.N:
            tag = f"{geo}x{mat}@N{N}"
            if tag in out["cases"]:
                continue
            rec = {"geometry": geo, "material": mat, "N": N}
            warm = build_case(geo, mat, N, seed=999_000)
            solve_sparse(warm, mat, solver="superlu")
            solve_sparse(warm, mat, solver="pardiso")
            sl, pd = [], []
            u_first = None
            for r in range(a.n_repeats):
                case = build_case(geo, mat, N, seed=1000 * r + 1)
                u, p = solve_sparse(case, mat, solver="superlu")
                sl.append(p)
                _, q = solve_sparse(case, mat, solver="pardiso")
                pd.append(q)
                if r == 0:
                    u_first = u
            rec["cpu_superlu_s"] = [p["t_total_s"] for p in sl]
            rec["cpu_pardiso_s"] = [p["t_total_s"] for p in pd]
            rec["cpu_newton_iters"] = [p["n_newton_iters_total"] for p in sl]
            rec["cpu_superlu_median_s"] = float(np.median(rec["cpu_superlu_s"]))
            rec["cpu_pardiso_median_s"] = float(np.median(rec["cpu_pardiso_s"]))
            rec["cpu_best_median_s"] = min(rec["cpu_superlu_median_s"], rec["cpu_pardiso_median_s"])
            if a.workers > 1:
                rec["cpu_throughput"] = cpu_throughput(geo, mat, N, a.workers, a.per_worker)
            if device.type == "cuda":
                g = run_gpu_case(geo, mat, N, a.gpu_repeats, a.batch_sizes, device)
                rec["gpu"] = {}
                for bs, v in g.items():
                    tot = [x["t_total_s"] for x in v["repeats"]]
                    rec["gpu"][str(bs)] = {"t_total_s": tot, "per_sample_median_s": float(np.median(tot)) / bs}
            # agreement on the first sample (seed 1) with the validated batched Newton solver (the GPU solver's code)
            from omar_pfem.efficient_cpu_fem import reference_dense
            u_ref = reference_dense(build_case(geo, mat, N, seed=1), mat)
            rec["rel_diff_cpu_vs_dense_reference"] = float(np.linalg.norm(u_first - u_ref) / np.linalg.norm(u_ref))
            out["cases"][tag] = rec
            save(out, a.out_json)
            gtxt = " ".join(f"GPU bs={k} {1000 * v['per_sample_median_s']:.1f} ms/sample" for k, v in rec.get("gpu", {}).items())
            ttxt = (f"CPU x{rec['cpu_throughput']['workers']} {1000 * rec['cpu_throughput']['per_sample_s']:.1f} ms/sample"
                    if "cpu_throughput" in rec else "")
            print(f"CGA {tag}: CPU SuperLU {1000 * rec['cpu_superlu_median_s']:.1f} ms, PARDISO "
                  f"{1000 * rec['cpu_pardiso_median_s']:.1f} ms, {ttxt}; {gtxt}; "
                  f"diff {rec.get('rel_diff_cpu_vs_dense_reference', float('nan')):.1e}", flush=True)


# ------------------------------------------------------------------ part B: same algorithm, CPU PARDISO
def newton_pardiso(residual_fn, jac_fn, u0, f_ext, tol, atol, max_iter, line_search=True):
    """The Newton loop of assembled_direct_solver._newton_cudss_reuse_analysis (same convergence test, same
    Armijo backtracking, same du = J^-1 (-F)), with the cuDSS phases replaced by MKL PARDISO phases (11 once,
    22 + 33 every iteration) on the upper triangle (real symmetric indefinite, mtype -2)."""
    from omar_pfem.assembled_direct_solver import _discover_mkl_rt
    _discover_mkl_rt()
    from pypardiso import PyPardisoSolver

    def F_eval(uu):
        return residual_fn(uu, None, f_ext)

    u = u0.clone()
    F = F_eval(u)
    f0 = float(torch.linalg.vector_norm(F))
    stats = {"n_newton_iters": 0, "t_jacobian_s": 0.0, "t_coalesce_s": 0.0, "t_analysis_s": 0.0,
             "t_factorization_s": 0.0, "t_solve_s": 0.0, "t_line_search_s": 0.0, "converged": False}
    solver = PyPardisoSolver(mtype=-2)
    A = row0 = col0 = keep = inv = None
    try:
        for it in range(max_iter):
            fnorm = float(torch.linalg.vector_norm(F))
            if fnorm < atol or (it > 0 and fnorm < tol * f0):
                stats["converged"] = True
                break
            stats["n_newton_iters"] += 1
            t0 = time.perf_counter()
            val, row, col, shape = jac_fn(u, None)
            stats["t_jacobian_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            val = val.detach().cpu().numpy()
            if A is None:
                row0 = row.cpu().numpy().astype(np.int64)
                col0 = col.cpu().numpy().astype(np.int64)
                keep = row0 <= col0                                       # upper triangle (PARDISO convention)
                key = row0[keep] * shape[1] + col0[keep]
                ukey, inv = np.unique(key, return_inverse=True)
                ur, uc = ukey // shape[1], ukey % shape[1]
                indptr = np.zeros(shape[0] + 1, dtype=np.int64)
                np.add.at(indptr, ur + 1, 1)
                indptr = np.cumsum(indptr)
                A = sp.csr_matrix((np.zeros(ukey.size), uc.astype(np.int32), indptr), shape=shape)
                solver._check_A(A)
                do_analysis = True
            else:
                r_now = row.cpu().numpy()
                c_now = col.cpu().numpy()
                if not (np.array_equal(r_now, row0) and np.array_equal(c_now, col0)):
                    raise RuntimeError("Jacobian sparsity pattern changed mid-solve")
                do_analysis = False
            A.data[:] = np.bincount(inv, weights=val[keep], minlength=A.nnz)
            stats["t_coalesce_s"] += time.perf_counter() - t0
            b = (-F).detach().cpu().numpy().astype(np.float64)
            if do_analysis:
                t0 = time.perf_counter()
                solver.set_phase(11)
                solver._call_pardiso(A, b)
                stats["t_analysis_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            solver.set_phase(22)
            solver._call_pardiso(A, b)
            t1 = time.perf_counter()
            solver.set_phase(33)
            x = solver._call_pardiso(A, b)
            t2 = time.perf_counter()
            stats["t_factorization_s"] += t1 - t0
            stats["t_solve_s"] += t2 - t1
            du = torch.from_numpy(np.ascontiguousarray(x)).to(dtype=u.dtype)
            t0 = time.perf_counter()
            if line_search:
                alpha = 1.0
                for _ in range(30):
                    Fn = F_eval(u + alpha * du)
                    if float(torch.linalg.vector_norm(Fn)) <= (1 - 1e-4 * alpha) * fnorm:
                        break
                    alpha *= 0.5
            else:
                alpha = 1.0
            u = u + alpha * du
            F = F_eval(u)
            stats["t_line_search_s"] += time.perf_counter() - t0
        else:
            stats["converged"] = float(torch.linalg.vector_norm(F)) < max(atol, tol * f0)
    finally:
        try:
            solver.free_memory(everything=True)
        except Exception:
            pass
    stats["final_rel_residual"] = float(torch.linalg.vector_norm(F)) / max(f0, 1e-300)
    return u, stats


def solve_cpu_same_algorithm(nodes, elements, free_dofs, fext_full, *mat_params, material="neo_hookean",
                             order="Q4", tol=1e-8, max_iter=30, dtype=torch.float64):
    """solve_assembled_direct(..., reuse_analysis=True, symmetric_bc=True, matrix_type='symmetric') with the
    linear algebra on the CPU: identical residual and Jacobian code, device = CPU."""
    from omar_pfem.matrix_free_solver import element_energy_order_agnostic, precompute_shape_data
    from omar_pfem.materials_torch import get_material_fns as get_material_fns_torch
    from omar_pfem.assembled_direct_solver import build_sparse_jac_fn
    device = torch.device("cpu")
    n_nodes = nodes.shape[0]
    n_dof = 2 * n_nodes
    free_mask_dof = torch.zeros(n_dof, dtype=torch.bool)
    free_mask_dof[torch.as_tensor(np.asarray(free_dofs), dtype=torch.long)] = True
    xy = torch.tensor(nodes, dtype=dtype)
    quad = torch.tensor(elements, dtype=torch.long)
    energy_density_fn, _ = get_material_fns_torch(material)
    shape_data = precompute_shape_data(order, device, dtype)
    elem_params = tuple(torch.as_tensor(p, dtype=dtype) for p in mat_params)
    f_ext_flat = torch.tensor(fext_full, dtype=dtype)

    def energy_fn(u_flat):
        return element_energy_order_agnostic(xy, quad, u_flat.reshape(n_nodes, 2), elem_params, energy_density_fn,
                                             shape_data, dtype)

    def residual(u_flat, _A, f_ext):
        res = torch.func.grad(energy_fn)(u_flat) - f_ext
        return torch.where(free_mask_dof, res, u_flat)

    jac_fn = build_sparse_jac_fn(nodes, elements, *mat_params, free_mask_dof=free_mask_dof, material=material,
                                 order=order, device=device, dtype=dtype, symmetric_bc=True)
    u0 = torch.zeros(n_dof, dtype=dtype)
    u, stats = newton_pardiso(residual, jac_fn, u0, f_ext_flat, tol=tol, atol=1e-12, max_iter=max_iter)
    return u.reshape(n_nodes, 2).numpy(), stats


def part_b(a, device, out):
    from omar_pfem.high_dof_convergence_study import build_mesh_and_bcs
    from omar_pfem.assembled_direct_solver import solve_assembled_direct
    out.setdefault("rows", {})
    dtype = torch.float64
    if device.type == "cuda":                                           # untimed warm-up of the GPU path
        nodes, elements, free, fext, (mu, lam) = build_mesh_and_bcs("B1", "Q4", 41, "neo_hookean", device, dtype)
        solve_assembled_direct(nodes, elements, free, fext, mu, lam, dtype=dtype, tol=1e-8, material="neo_hookean",
                               order="Q4", device=device, reuse_analysis=True, symmetric_bc=True,
                               matrix_type="symmetric")
    nodes, elements, free, fext, (mu, lam) = build_mesh_and_bcs("B1", "Q4", 41, "neo_hookean", torch.device("cpu"), dtype)
    solve_cpu_same_algorithm(nodes, elements, free, fext, mu, lam)      # untimed warm-up of the CPU path
    for N in a.N_large:
        key = str(N)
        if key in out["rows"] and "cpu_wall_s" in out["rows"][key]:
            continue
        row = out["rows"].get(key, {"N": N})
        u_gpu = None
        if device.type == "cuda" and "gpu_wall_s" not in row:
            nodes, elements, free, fext, (mu, lam) = build_mesh_and_bcs("B1", "Q4", N, "neo_hookean", device, dtype)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = time.time()
            u_gpu, st = solve_assembled_direct(nodes, elements, free, fext, mu, lam, dtype=dtype, tol=1e-8,
                                               material="neo_hookean", order="Q4", device=device,
                                               reuse_analysis=True, symmetric_bc=True, matrix_type="symmetric",
                                               return_stats=True)
            torch.cuda.synchronize()
            row.update({"n_dof": int(2 * nodes.shape[0]), "gpu_wall_s": time.time() - t0,
                        "gpu_peak_mem_mb": torch.cuda.max_memory_allocated(device) / 1e6,
                        "gpu_stats": {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in (st or {}).items()}})
            np.save(os.path.join(os.path.dirname(a.out_json) or ".", f"u_gpu_N{N}.npy"), u_gpu)
            del nodes, elements, free, fext, mu, lam
            torch.cuda.empty_cache()
            out["rows"][key] = row
            save(out, a.out_json)
        nodes, elements, free, fext, (mu, lam) = build_mesh_and_bcs("B1", "Q4", N, "neo_hookean", torch.device("cpu"), dtype)
        t0 = time.time()
        u_cpu, st = solve_cpu_same_algorithm(nodes, elements, free, fext, mu, lam)
        row.update({"n_dof": int(2 * nodes.shape[0]), "cpu_wall_s": time.time() - t0, "cpu_stats": st})
        path = os.path.join(os.path.dirname(a.out_json) or ".", f"u_gpu_N{N}.npy")
        if u_gpu is None and os.path.exists(path):
            u_gpu = np.load(path)
        if u_gpu is not None:
            row["rel_diff_cpu_vs_gpu"] = float(np.linalg.norm(u_cpu - u_gpu) / np.linalg.norm(u_gpu))
        out["rows"][key] = row
        save(out, a.out_json)
        print(f"CGB N={N} ({row['n_dof']:,} dof): GPU {row.get('gpu_wall_s', float('nan')):.2f} s, CPU {row['cpu_wall_s']:.2f} s "
              f"({st['n_newton_iters']} Newton, converged {st['converged']}; jac {st['t_jacobian_s']:.1f} s, analysis "
              f"{st['t_analysis_s']:.1f} s, factor {st['t_factorization_s']:.1f} s, solve {st['t_solve_s']:.1f} s), "
              f"diff {row.get('rel_diff_cpu_vs_gpu', float('nan')):.1e}", flush=True)
        del nodes, elements, free, fext, mu, lam, u_cpu


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part", choices=["A", "B"], required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--N", type=int, nargs="*", default=[13, 17, 21])
    ap.add_argument("--n_repeats", type=int, default=5)
    ap.add_argument("--gpu_repeats", type=int, default=3)
    ap.add_argument("--batch_sizes", type=int, nargs="*", default=[1, 128])
    ap.add_argument("--workers", type=int, default=0, help="CPU throughput workers (default: allocated cores)")
    ap.add_argument("--per_worker", type=int, default=4)
    ap.add_argument("--N_large", type=int, nargs="*", default=[401, 701, 1001, 1401])
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--require_gpu", default="A100", help="abort unless the GPU name contains this ('' disables)")
    a = ap.parse_args()
    a.workers = a.workers or n_cores()
    torch.set_num_threads(n_cores())
    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    out = json.load(open(a.out_json)) if os.path.exists(a.out_json) else {}
    out["environment"] = environment(device)
    print("env " + json.dumps(out["environment"]), flush=True)
    if device.type == "cuda" and a.require_gpu and a.require_gpu not in (out["environment"]["gpu"] or ""):
        raise SystemExit(f"ABORT: GPU is {out['environment']['gpu']}, the manuscript's timings are on {a.require_gpu}")
    (part_a if a.part == "A" else part_b)(a, device, out)
    save(out, a.out_json)
    print("CG done", flush=True)


if __name__ == "__main__":
    main()
