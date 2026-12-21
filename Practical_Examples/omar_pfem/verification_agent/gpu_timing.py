"""Two cost measurements missing from the comparisons (gap audit of 21 Dec 2026; pre-registered in
gpu_timing_preregistration.json).

(A) A second published performance claim. NVIDIA reports for cuDSS 1.0 on engineering matrices "factorisation 5.9
    times and solve 151 times faster than MKL" (geometric means, B200; the survey of 16 Dec). Here the same phases are
    timed on this project's own matrices: the consistent tangent of the optimised P2 neo-Hookean solver at the
    converged state of sample 0 of each of the 8 hand-made classes, levels 32, 64 and 128 (about 9,000 to 400,000
    unknowns). cuDSS (nvmath bindings, general matrix, analysis / factorisation / solve) on the GPU against MKL
    PARDISO (pypardiso, phases 11 / 22 / 33) on the CPU cores of the same node; best of 3 repetitions; both
    solutions checked (relative residual <= 1e-8).

(B) The cost of generating the training data with the optimised solver. Every break-even so far charged the data
    generation at the CPU reference solver's time (stated as a caveat). Here the optimised solver (fem_fast: cuDSS
    on the GPU and PARDISO on the CPU, batch 1) is timed at each class's verified REFERENCE level and mesh on 5 test
    samples, for the 8 hand-made classes and the 24 classes of round NG, its solutions checked against the stored
    references (relative difference <= 1e-6). The break-even is then recomputed with generation = 100 x this time.

    python -m omar_pfem.verification_agent.gpu_timing claim | reference | compact
"""
import argparse
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "gpu_timing_runs")
Z_CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
             "G_nh_stepped_plate", "H_nh_beam_hole")
CLAIM_LEVELS = (32, 64, 128)
REPS = 3


def _p(name):
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)


def tangent_at_solution(cls, n, device):
    """Converged state of sample 0 at level n (optimised solver) and the tangent there (scipy CSR, free DOFs)."""
    import scipy.sparse as sp
    import torch
    from omar_pfem.verification_agent import fem_fast as FF
    (prob, L), = FF._levels(cls, n, [0])
    D = FF.Discretisation(prob, L, device)
    uf = None
    for steps in (1, 2, 4, 8):
        try:
            uf, _ = FF.solve_cudss(D, nsteps=steps) if device.startswith("cuda") else (
                FF.newton_scipy(D, nsteps=steps, solver="pardiso"), None)
            break
        except Exception:                                          # noqa: BLE001
            uf = None
    if uf is None:
        raise RuntimeError("no converged state")
    K = sp.coo_matrix((D.tangent_values(uf).cpu().numpy(), (D.row.cpu().numpy(), D.col.cpu().numpy())),
                      shape=(D.m, D.m)).tocsr()
    K.sum_duplicates()
    b = -D.residual(torch.zeros_like(uf), 1.0).cpu().numpy()      # a representative right-hand side
    return K, b


def pardiso_phases(K, b):
    import pypardiso
    best = {"analysis": np.inf, "factorization": np.inf, "solve": np.inf}
    x = None
    for _ in range(REPS):
        ps = pypardiso.PyPardisoSolver()
        for ph, key in ((11, "analysis"), (22, "factorization"), (33, "solve")):
            ps.set_phase(ph)
            t0 = time.perf_counter()
            r = ps._call_pardiso(K, b)
            best[key] = min(best[key], time.perf_counter() - t0)
            if ph == 33:
                x = r
        ps.free_memory(everything=True)
    res = float(np.linalg.norm(K @ x - b) / np.linalg.norm(b))
    return best | {"rel_residual": res, "threads": os.environ.get("MKL_NUM_THREADS", "default")}


def cudss_phases(K, b):
    import nvmath.bindings.cudss as cudss
    import torch
    from torch_sla.backends.nvmath_backend import CUDA_R_32I, _DTYPE_MAP
    dev = "cuda"
    crow = torch.tensor(K.indptr, dtype=torch.int32, device=dev)
    ccol = torch.tensor(K.indices, dtype=torch.int32, device=dev)
    val = torch.tensor(K.data, dtype=torch.float64, device=dev)
    m = K.shape[0]
    vt = _DTYPE_MAP[val.dtype]
    best = {"analysis": np.inf, "factorization": np.inf, "solve": np.inf}
    x_out = None
    for _ in range(REPS):
        handle = cudss.create()
        cudss.set_stream(handle, torch.cuda.current_stream().cuda_stream)
        config = cudss.config_create()
        data = cudss.data_create(handle)
        A = cudss.matrix_create_csr(m, m, val.numel(), crow.data_ptr(), 0, ccol.data_ptr(), val.data_ptr(), CUDA_R_32I,
                                    vt, cudss.MatrixType.GENERAL.value, cudss.MatrixViewType.FULL.value,
                                    cudss.IndexBase.ZERO.value)
        bb = torch.tensor(b, dtype=torch.float64, device=dev).unsqueeze(0).contiguous()
        xx = torch.zeros_like(bb)
        bd = cudss.matrix_create_dn(m, 1, m, bb.data_ptr(), vt, cudss.Layout.COL_MAJOR.value)
        xd = cudss.matrix_create_dn(m, 1, m, xx.data_ptr(), vt, cudss.Layout.COL_MAJOR.value)
        for ph, key in ((cudss.Phase.ANALYSIS, "analysis"), (cudss.Phase.FACTORIZATION, "factorization"),
                        (cudss.Phase.SOLVE, "solve")):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            cudss.execute(handle, ph.value, config, data, A, xd, bd)
            torch.cuda.synchronize()
            best[key] = min(best[key], time.perf_counter() - t0)
        x_out = xx.squeeze(0).cpu().numpy()
        for d in (xd, bd, A):
            cudss.matrix_destroy(d)
        cudss.data_destroy(handle, data)
        cudss.config_destroy(config)
        cudss.destroy(handle)
    res = float(np.linalg.norm(K @ x_out - b) / np.linalg.norm(b))
    return best | {"rel_residual": res, "gpu": torch.cuda.get_device_name(0)}


def claim(log=print):
    path = _p("claim.json")
    R = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    done = {(r["class"], r["n"]) for r in R["rows"]}
    for cls in Z_CLASSES:
        for n in CLAIM_LEVELS:
            if (cls, n) in done:
                continue
            row = {"class": cls, "n": n}
            try:
                K, b = tangent_at_solution(cls, n, "cuda")
                row.update(n_dof=int(K.shape[0]), nnz=int(K.nnz), pardiso=pardiso_phases(K, b), cudss=cudss_phases(K, b))
            except Exception as e:                                 # noqa: BLE001
                row["failed"] = f"{type(e).__name__}: {str(e)[:200]}"
            R["rows"].append(row)
            json.dump(R, open(path, "w"), indent=1, default=float)
            log(f"claim {cls} L{n}: " + json.dumps({k: row.get(k) for k in ("n_dof", "failed")}, default=float))
    return R


def reference(log=print):
    """Optimised solver at each class's reference level (5 test samples), checked against the stored reference."""
    import torch
    from omar_pfem.verification_agent import fem_fast as FF
    pre = json.load(open(os.path.join(HERE, "ng_preregistration.json")))
    path = _p("reference.json")
    R = json.load(open(path)) if os.path.exists(path) else {"rows": []}
    done = {r["class"] for r in R["rows"]}
    for cls in list(Z_CLASSES) + pre["classes"]:
        if cls in done:
            continue
        Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
        n = int(Z["level"])
        row = {"class": cls, "n": n, "mesh": str(Z["mesh"]) if "mesh" in Z else "uniform"}
        try:
            lv = FF._levels(cls, n, range(6))
            for impl, dev in (("fast_p2_cudss", "cuda"), ("fast_p2_cpu", "cpu")):
                ts, errs = [], []
                for k, (p, L) in enumerate(lv):
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    D = FF.Discretisation(p, L, dev)
                    uf = None
                    for steps in (1, 2, 4, 8):
                        try:
                            uf = FF.solve_cudss(D, nsteps=steps)[0] if dev == "cuda" else \
                                FF.newton_scipy(D, nsteps=steps, solver="pardiso")
                            if torch.isfinite(uf).all():
                                break
                        except Exception:                          # noqa: BLE001
                            uf = None
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    if k > 0:                                       # sample 0 = warm-up
                        ts.append(time.perf_counter() - t0)
                    if uf is not None:
                        un = FF.to_level_vector(D, L, uf)[L["vmap"]]
                        ref = Z[f"u_{k}"]
                        errs.append(float(np.linalg.norm(un - ref) / np.linalg.norm(ref)))
                row[impl] = {"seconds_per_sample": float(np.mean(ts)), "max_rel_diff_to_reference": max(errs) if errs else None,
                             "solved": len(errs), "n_dof": int(D.m)}
            row["reference_cpu_seconds_per_sample"] = float(np.mean(Z["seconds"]))
        except Exception as e:                                     # noqa: BLE001
            row["failed"] = f"{type(e).__name__}: {str(e)[:200]}"
        R["rows"].append(row)
        json.dump(R, open(path, "w"), indent=1, default=float)
        log(f"reference {cls}: " + json.dumps({k: v for k, v in row.items() if k in ("n", "failed", "fast_p2_cudss")}, default=float)[:200])
    return R


def compact():
    for f in ("claim.json", "reference.json"):
        p = os.path.join(OUT, f)
        if not os.path.exists(p):
            continue
        for r in json.load(open(p))["rows"]:
            if "failed" in r:
                print(f, r["class"], r["n"], "FAILED", r["failed"][:80])
            elif f == "claim.json":
                print("claim", r["class"], r["n"], r["n_dof"], *(f"{s}:{r[s][k]:.4f}" for s in ("pardiso", "cudss")
                                                                  for k in ("analysis", "factorization", "solve")),
                      f"res {r['pardiso']['rel_residual']:.0e}/{r['cudss']['rel_residual']:.0e}")
            else:
                print("ref", r["class"], r["n"], *(f"{k}:{r[k]['seconds_per_sample']:.3f}/{r[k]['max_rel_diff_to_reference']:.0e}"
                                                   for k in ("fast_p2_cudss", "fast_p2_cpu")),
                      f"refCPU:{r['reference_cpu_seconds_per_sample']:.2f}")


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    a = ap.parse_args()
    {"claim": claim, "reference": reference, "compact": compact}[a.cmd]()
