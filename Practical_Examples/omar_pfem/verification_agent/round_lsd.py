"""Round LSD (large-scale study, phase 2 of transfer/LS_PLAN.md): training and test data at the mesh level the pilot
verified (31 Dec 2026; lsd_preregistration.json, frozen before any data; guide transfer/LSD_DATA.md).

Finite elements only. For four 3D bodies of round Z3 (no_zoo3d.CLASSES3D) every sample of round Z3's own parameter sets
(Latin hypercube: 20 test samples with seed 2, 100 training samples with seed 1, as no_zoo3d.data draws them) is solved
at the body's reference level of the pilot (round_ls: the coarse level of the first pair with d(n, 2n) <= 1e-4; for C4
the level whose error against the exact solution is <= 1e-4), with the pilot's own setup and CPU solver (round_ls.setup,
round_ls._cpu_solve: Newton with algebraic multigrid, load steps 1, 2, 4, 8, 16). Per sample:

  * <split>_<k>.npz: P2 node coordinates (Nn, 3), P2 tetrahedra (ne, 10), displacement (Nn, 3), boundary flags (Nn, 3)
    (no_zoo3d.node_flags, round Z3's format), element-mean von Mises stress (ne), parameters, level;
  * <split>_<k>.json: unknowns, elements, mesh checksum, host, times (setup, Newton, Krylov), load steps, iterations,
    peak memory, strain energy, smallest Jacobian, the checks below, and for C4 the error against the exact solution;
  * surface_<split>_<k>.npz: the boundary surface with displacement and von Mises stress (figures).

Checks of every sample (a sample is "ok" only if all hold; nothing is stored silently wrong): the vector unknown 3 i + c
lies at P2 node i (the numbering of the stored (Nn, 3) field); the file read back equals the solution bit for bit
(Dirichlet values included) and gives the same residual (relative difference <= 1e-12); every Jacobian is positive; the
residual of the stored solution relative to r_ref = max(|b0|, |R(0, 1)| if finite) is <= 1e-8, where b0 is the
linearised full-load right-hand side (ls_solver.predictor_rhs, the |R0| of the Newton criterion; R(0, 1) is not finite
for C3, whose imposed twist inverts elements at zero displacement); for C4 the exact error is recorded.

Spot checks (pre-registered): for test samples 0, 1, 2 of T1, C2 and C3 the level 2n is solved too and d(n, 2n) (the
pilot's mesh-to-mesh relative L2 difference, ls_compare) is recorded with an error map on the level-n surface
(ls_runs/spot/<body>/test_<k>.json, .npz); at most two attempts each, and the memory guard of level 2n is checked
again with its actual unknowns after its setup. They are submitted to start after the data elements that hold test
samples 0-9 have ended, so that level n is read from the stored data (the score reports label_verified).

Guards: before each sample its time is predicted (1.5 x the slowest finished sample of this job, clock time of the whole
sample: setup, every load-step attempt, checks, files, C4 exact error; before the first one 3 x the pilot corner's time)
and the job stops cleanly, with a message, when it would exceed the remaining budget (LSD_HOURS); after the setup the
peak memory is predicted as the resident memory before the sample (after malloc_trim has returned the free memory glibc
keeps from earlier samples) + the increment of the sample's own unknowns (pilot: at most 21.46 kB per unknown, + 15 %;
stored as mem_inc_GB) and a sample above the limit (plan or LSD_MEM_GB) is recorded as skipped (it does not use up an
attempt; a later job solves it when its resident memory now + mem_inc_GB fits its limit). A Newton failure, or any
other error of the sample after its setup (recorded with its traceback), is recorded as failed and the job goes on; a
memory or file-system error (also PyTorch's "can't allocate memory" and "No space left on device" inside other
exceptions), or a job killed during a sample, counts as an attempt; after two attempts the sample is recorded as failed
(no endless re-runs). Resumable: stored samples (ok or failed) are not computed again. Post-hoc changes go, labelled,
into lsd_amendments.json (not into the frozen plan); the score prints them and copies them into lsd_score.json.

    python -m omar_pfem.verification_agent.round_lsd precheck        CPU-AMG against PARDISO (round_ls) + plan + disk
    python -m omar_pfem.verification_agent.round_lsd map             array index -> body and samples
    python -m omar_pfem.verification_agent.round_lsd data <1..48>    one chunk of 10 samples
    python -m omar_pfem.verification_agent.round_lsd spot <1..9>     one spot check d(n, 2n)
    python -m omar_pfem.verification_agent.round_lsd score           -> lsd_score.json

LSD_TEST (JSON; local tests only, never set by the job scripts) replaces levels, splits, chunk, spot samples and the
spot factor; every output then carries test_mode and the score refuses to count it.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import traceback

import numpy as np

from omar_pfem.verification_agent import round_ls as RLS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ls_runs", "data")
SPOT = os.path.join(HERE, "ls_runs", "spot")
PREREG = os.path.join(HERE, "lsd_preregistration.json")
AMEND = os.path.join(HERE, "lsd_amendments.json")
SCORE = os.path.join(HERE, "lsd_score.json")
C4 = "C4_hollow_sphere_pressure"
MAX_ATTEMPTS = 2
MEM_TEXTS = ("defaultcpuallocator", "can't allocate memory", "cannot allocate memory", "out of memory")
DISK_TEXTS = ("no space left on device",)
SELECT = "select[hname!=makalu83 && hname!=makalu85 && hname!=makalu94 && hname!=makalu95] span[hosts=1]"


def plan():
    """The frozen plan, with the local test overrides of LSD_TEST."""
    with open(PREREG) as fh:
        P = json.load(fh)
    t = os.environ.get("LSD_TEST")
    if t:
        o = json.loads(t)
        P = dict(P)
        P["test_mode"] = True
        for k in ("levels", "splits", "chunk", "spot_samples", "spot_factor", "pilot", "pilot_check"):
            if k in o:
                P[k] = o[k]
    return P


def prereg_md5():
    with open(PREREG, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def amendments():
    """Labelled post-hoc changes made after the freeze: lsd_amendments.json (optional, not part of the plan's md5), a
    JSON list of {"utc", "label", "text"}; [] if the file does not exist. A malformed file stops."""
    if not os.path.exists(AMEND):
        return []
    with open(AMEND) as fh:
        A = json.load(fh)
    if not isinstance(A, list) or not all(isinstance(a, dict) and all(isinstance(a.get(k), str) for k in
                                                                       ("utc", "label", "text")) for a in A):
        raise SystemExit(f"STOP: {AMEND} must be a JSON list of {{\"utc\", \"label\", \"text\"}} (strings)")
    return A


def source_md5(name):
    """md5 of the source text of a function of the boundary-flag path, e.g. "no_zoo.boundary_flags" or
    "general3d.General3D.facet_sets" (module of omar_pfem.verification_agent, then attributes)."""
    import importlib
    import inspect
    mod, *attrs = name.split(".")
    obj = importlib.import_module(f"omar_pfem.verification_agent.{mod}")
    for a in attrs:
        obj = getattr(obj, a)
    return hashlib.md5(inspect.getsource(obj).encode()).hexdigest()


def items(P, cls):
    """[(split, k, parameters)] of a body: round Z3's sets, test first."""
    from omar_pfem.verification_agent import no_zoo3d as Z
    out = []
    for split, n, seed in P["splits"]:
        par = Z.sample_params(cls, n, seed)
        out += [(split, k, par[k]) for k in range(n)]
    return out


def n_chunks(P):
    return math.ceil(sum(n for _, n, _ in P["splits"]) / P["chunk"])


def n_data(P):
    return n_chunks(P) * len(P["levels"])


def data_index(P, idx):
    """Array index 1..n_data -> (body, chunk): indices 1..12 the first body, 13..24 the second, ..."""
    if not 1 <= idx <= n_data(P):
        raise SystemExit(f"STOP: data index {idx} outside 1..{n_data(P)}")
    nc = n_chunks(P)
    return list(P["levels"])[(idx - 1) // nc], (idx - 1) % nc


def spot_list(P):
    return [(b, int(k)) for b, ks in P["spot_samples"].items() for k in ks]


def spot_index(P, idx):
    L = spot_list(P)
    if not 1 <= idx <= len(L):
        raise SystemExit(f"STOP: spot index {idx} outside 1..{len(L)}")
    return L[idx - 1]


def _ranges(ix):
    """[1, 2, 3, 5] -> "1-3,5" (LSF array indices)."""
    ix, out = sorted(ix), []
    for i in ix:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def bsub_data(name, ix, mem_mb):
    """The bsub line of data elements ix (lsd_job.sh, Batch72, 72 h) with mem_mb MB reserved."""
    return (f'bsub -J "{name}[{_ranges(ix)}]" -q Batch72 -R "{SELECT} rusage[mem={mem_mb}]" -n 8 -W 72:00 '
            f'-o lsd.%J.%I.out -e lsd.%J.%I.err < lsd_job.sh')


def bsub_lines(P):
    """The four submission lines: lsdf = the first chunk of every spot-checked body (it holds the spot samples), the
    other data elements by reserved memory, and the spot checks, which start only after lsdf has ended (so that they
    read level n from the data file and check the stored label's own mesh)."""
    nc, B = n_chunks(P), list(P["levels"])
    first = sorted(B.index(b) * nc + 1 for b in P["spot_samples"])
    mem = {i: P["rusage_MB"][data_index(P, i)[0]] for i in range(1, n_data(P) + 1)}
    if len({mem[i] for i in first}) != 1:
        raise SystemExit("STOP: the first chunks of the spot-checked bodies need different memory reservations")
    L = [bsub_data("lsdf", first, mem[first[0]])]
    for m in sorted(set(mem.values())):
        rest = [i for i in mem if mem[i] == m and i not in first]
        if rest:
            L.append(bsub_data("lsd", rest, m))
    L.append(f'bsub -J "lsds[{_ranges(range(1, len(spot_list(P)) + 1))}]" -w "ended(lsdf)" -gpu '
             f'"num=1:mode=exclusive_process" -q BatchGPU -R "{SELECT} rusage[mem={P["rusage_MB"]["spot"]}]" -n 8 '
             f'-W 24:00 -o lsds.%J.%I.out -e lsds.%J.%I.err < lsds_job.sh')
    return L


def _vmrss_gb():
    """Resident memory now (GB of 1e6 kB, the unit of round_ls._rss_gb)."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / 1e6
    except OSError:
        pass
    return 0.0


def _trim():
    """Returns the free memory glibc keeps from earlier samples to the system (malloc_trim), so that the resident
    memory before a sample is the job's live memory and not counted twice by the memory guard (tester, C4 level 8, three
    samples in one job: 0.29, 1.09, 1.54 GB before the samples without it, 0.42 GB with it, same peaks). False where it
    is not available (not glibc): the guard then stays conservative (each row records malloc_trim)."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        return True
    except Exception:                                      # noqa: BLE001  (no glibc: nothing to trim)
        return False


def _reset_peak():
    """Resets the kernel's peak resident memory of this process (VmHWM). Writing 5 to /proc/self/clear_refs resets
    getrusage's ru_maxrss too (checked in the test container, Linux 6.18: 1.59 GB -> 0.03 GB), so both peak_rss_GB
    (round_ls._rss_gb) and peak_sample_GB are the peak since this reset, i.e. of this sample. False where the kernel
    refuses: then both are the job's cumulative peak (each row records peak_reset)."""
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        return True
    except OSError:
        return False


def _hwm_gb():
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


def _gmsh_version():
    import gmsh
    return gmsh.__version__


def _mem_limit(P, cls):
    return float(os.environ.get("LSD_MEM_GB") or P["mem_guard_GB"][cls])


def _transient(e):
    """MemoryError or OSError when an exception (or a message) reports a lack of memory (PyTorch's CPU allocator,
    ENOMEM) or a full disk, also inside gmsh or meshio exceptions of any type; None otherwise."""
    m = " ".join(str(x) for x in (e, getattr(e, "__cause__", None)) if x is not None).lower()
    if any(t in m for t in DISK_TEXTS):
        return OSError
    if any(t in m for t in MEM_TEXTS):
        return MemoryError
    return None


def c4_exact_at(Ra, pr, mu, lam):
    """round_ls.c4_exact for any outer radius Ra and pressure pr (round_ls takes them from the pilot corner): the same
    boundary value problem, solver, tolerance and residual check. Returns u(X) for points X (m, 3)."""
    from scipy.integrate import solve_bvp

    def P(lr, lt):
        lnJ = np.log(lr * lt * lt)
        return mu * (lr - 1 / lr) + lam * lnJ / lr, mu * (lt - 1 / lt) + lam * lnJ / lt

    def f(R, y):
        r, lr = y
        lt = r / R
        Pr, Pt = P(lr, lt)
        dlt = (lr - lt) / R
        dPr_dlr = mu * (1 + 1 / lr ** 2) + lam * (1 - np.log(lr * lt * lt)) / lr ** 2
        dPr_dlt = 2 * lam / (lt * lr)
        return np.vstack([lr, (-2 * (Pr - Pt) / R - dPr_dlt * dlt) / dPr_dlr])

    Rg = np.linspace(1.0, Ra, 2000)
    sol = solve_bvp(f, lambda ya, yb: np.array([P(ya[1], ya[0])[0] + pr, P(yb[1], yb[0] / Ra)[0]]), Rg,
                    np.vstack([Rg, np.ones_like(Rg)]), tol=1e-10, max_nodes=2000000)
    if sol.status != 0 or np.max(np.abs(sol.rms_residuals)) > 1e-8:
        raise RuntimeError(f"c4_exact_at: solve_bvp failed ({sol.message})")

    def u(X):
        R = np.linalg.norm(X, axis=1)
        return X * (sol.sol(R)[0] / R - 1)[:, None]
    return u


def nodal_layout(S):
    """Scalar P2 basis of the setup's mesh, P2 node coordinates (Nn, 3) and element nodes (ne, 10). Checks the numbering
    the stored (Nn, 3) field relies on: vector unknown 3 i + c at scalar node i, element unknown 3 a + c = 3 x node a + c."""
    import skfem as fem
    b = S["b"]
    sb = fem.Basis(S["msh"], b.elem.elem, quadrature=b.quadrature)
    if 3 * sb.N != b.N:
        raise RuntimeError(f"numbering check: {b.N} vector unknowns, {sb.N} scalar nodes")
    for c in range(3):
        if not np.allclose(b.doflocs[:, c::3], sb.doflocs, rtol=0, atol=1e-12):
            raise RuntimeError(f"numbering check: vector unknown 3 i + {c} is not at scalar node i")
        if not np.array_equal(b.element_dofs[c::3], 3 * sb.element_dofs + c):
            raise RuntimeError(f"numbering check: element unknowns of component {c} differ from 3 x node + {c}")
    return sb, sb.doflocs.T.copy(), sb.element_dofs.T.astype(np.int32)


def _residual(D, uf):
    return float(D.residual(uf, 1.0).norm())


def _residual_ref(D):
    """Reference of the stored label's residual ratio: max(|b0|, |R(0, 1)| if finite). b0 = ls_solver.predictor_rhs
    (D, 0, 0, 1) is the linearised full-load right-hand side, the first-order residual size that ls_solver.newton_amg
    takes as |R0| of its criterion; R(0, 1), the residual at zero free displacement, is not finite where the imposed
    displacement inverts the elements next to a Dirichlet face (C3's twist). predictor_rhs only adds load fraction 0 to
    D's cache of loads (D.load), so later residuals are unchanged. Returns (ref, "b0" or "R0", |b0|, |R(0, 1)| or None)."""
    import torch
    from omar_pfem.verification_agent import ls_solver as LS
    z = torch.zeros(D.m, dtype=torch.float64)
    b0 = float(LS.predictor_rhs(D, z, 0.0, 1.0).norm())
    r0 = float(D.residual(z, 1.0).norm())
    r0 = r0 if np.isfinite(r0) else None
    if r0 is not None and r0 > b0:
        return r0, "R0", b0, r0
    return b0, "b0", b0, r0


def solve_sample(P, cls, split, k, p, log, d):
    """One sample at the body's level: solve, checks, files. Returns its JSON row."""
    import gc
    from omar_pfem.verification_agent import no_zoo3d as Z
    level = int(P["levels"][cls])
    name = f"{split}_{k:03d}"
    p = [float(x) for x in p]
    desc = Z.CLASSES3D[cls]["description"](p)
    prob = Z.make(desc)
    grading = RLS.grading_of(prob)
    trimmed = _trim()
    rss0 = _vmrss_gb()
    own_peak = _reset_peak()
    t0 = time.perf_counter()
    try:
        S = RLS.setup(prob, level, grading)
    except (MemoryError, OSError):
        raise                                              # transient (memory, /tmp): counts as an attempt
    except Exception as e:                                 # noqa: BLE001  (gmsh, geometry): this sample's own failure
        T = _transient(e)
        if T:                                              # out of memory / disk full inside another exception type
            raise T(f"setup: {type(e).__name__}: {str(e)[:300]}") from e
        return {"body": cls, "split": split, "k": k, "params": p, "level": level, "host": os.uname().nodename,
                "failed": f"setup: {type(e).__name__}: {str(e)[:300]}", "prereg_md5": prereg_md5(),
                "test_mode": bool(P.get("test_mode")), "malloc_trim": trimmed}
    t_setup = time.perf_counter() - t0
    row = {"body": cls, "split": split, "k": k, "params": p, "names": Z.CLASSES3D[cls]["names"], "level": level,
           "grading": grading, "n_dof": int(S["b"].N), "elements": int(S["msh"].t.shape[1]), "setup_s": t_setup,
           "checksum": RLS._checksum(S), "host": os.uname().nodename, "prereg_md5": prereg_md5(),
           "test_mode": bool(P.get("test_mode")), "gmsh": _gmsh_version(), "mu": float(S["mu"]), "lam": float(S["lam"]),
           "peak_reset": bool(own_peak), "malloc_trim": trimmed}
    try:
        row = _solve_set_up(P, cls, p, log, d, name, level, prob, desc, S, row, rss0, own_peak)
    except (MemoryError, OSError):
        raise                                              # transient: counts as an attempt
    except Exception as e:                                 # noqa: BLE001  any other error of this sample: recorded
        T = _transient(e)
        if T:
            raise T(f"{type(e).__name__}: {str(e)[:300]}") from e
        row.pop("ok", None)
        row["failed"] = f"{type(e).__name__}: {str(e)[:300]}"
        row["error_type"] = type(e).__name__
        row["traceback"] = traceback.format_exc().splitlines()[-12:]
        row["peak_rss_GB"] = RLS._rss_gb()
        log(f"  error after the setup ({row['failed'][:200]}); recorded as failed, the job goes on")
    del S
    gc.collect()
    return row


def _solve_set_up(P, cls, p, log, d, name, level, prob, desc, S, row, rss0, own_peak):
    """solve_sample after the setup: memory guard, solve, checks, files (fills row and returns it)."""
    import gc
    import torch
    from omar_pfem.verification_agent import no_zoo3d as Z
    from omar_pfem.verification_agent import ls_solver as LS
    inc = 1.15 * P["mem_kb_per_unknown"] * row["n_dof"] / 1e6
    pred = rss0 + inc
    row["mem_inc_GB"] = inc                                # the sample's own part (a later job adds its resident memory)
    row["mem_pred_GB"] = pred
    if pred > _mem_limit(P, cls):
        row["skipped"] = f"memory: predicted {pred:.1f} GB > limit {_mem_limit(P, cls):.1f} GB"
        return row
    D, uf, st = RLS._cpu_solve(S, lambda m: log("  " + m))
    row["cpu"] = st
    if uf is None:
        T = _transient(st["failed"])
        if T:                                              # PyTorch out of memory, disk full: transient
            raise T(f"Newton: {st['failed']}")
        row["failed"] = f"Newton: {st['failed']}"
        row["peak_rss_GB"] = RLS._rss_gb()
        return row
    row["n_free"] = int(D.m)
    u_full = D.full(uf, 1.0).numpy()
    row["min_J"] = float(LS._min_J(D, uf, 1.0))
    row["energy"] = RLS.energy(D, uf)
    row["residual_ref"], row["residual_ref_kind"], row["residual_b0"], row["residual_R0"] = _residual_ref(D)
    row["residual"] = _residual(D, uf)
    ref = row["residual_ref"]
    row["residual_ratio"] = row["residual"] / ref if (np.isfinite(ref) and ref > 0) else None
    vm = RLS.von_mises_elements(D, uf)
    sb, nodes, elements = nodal_layout(S)
    flags = Z.node_flags(prob, desc, S["msh"], sb, nodes)
    U = u_full.reshape(-1, 3)
    f = os.path.join(d, name + ".npz")
    RLS._savez(f, True, nodes=nodes, elements=elements, u=U, flags=flags.astype(np.float32),
               vm=vm.astype(np.float32), params=np.array(p), level=level)
    with np.load(f) as z:                                  # the stored file is the solution, bit for bit
        back = z["u"].reshape(-1)
        same = (np.array_equal(back, u_full) and np.array_equal(z["nodes"], nodes)
                and np.array_equal(z["elements"], elements))
    row["stored_identical"] = bool(same)
    if same:
        r2 = _residual(D, torch.from_numpy(back[D.free].copy()))
        row["stored_residual"] = r2
        row["stored_residual_equal"] = bool(abs(r2 - row["residual"]) <= 1e-12 * abs(row["residual"]))
    if cls == C4:
        t1 = time.perf_counter()
        try:
            row["exact_rel_L2"] = RLS.exact_error(S, u_full, c4_exact_at(p[0], p[2], float(S["mu"]), float(S["lam"])))
        except (RuntimeError, MemoryError) as e:
            row["exact_failed"] = str(e)[:300]
        row["exact_s"] = time.perf_counter() - t1
    sf = RLS.surface(S, u_full, vm)
    row["surface_triangles"] = int(len(sf["tri"]))
    RLS._savez(os.path.join(d, f"surface_{name}.npz"), True, **sf)
    rr = row["residual_ratio"]
    row["checks"] = {"numbering": True, "stored_identical": row["stored_identical"],
                     "stored_residual_equal": row.get("stored_residual_equal", False),
                     "positive_jacobian": row["min_J"] > 0, "finite": bool(np.isfinite(U).all()),
                     "residual": rr is not None and bool(rr <= P["residual_max"])}
    if cls == C4:
        row["checks"]["exact_computed"] = "exact_rel_L2" in row
    row["ok"] = all(row["checks"].values())
    row["peak_rss_GB"] = RLS._rss_gb()
    row["peak_sample_GB"] = _hwm_gb() if own_peak else None
    it = sum(st["krylov_iters"]) + sum(st.get("predictor_krylov", []))
    row["krylov_rate_us"] = 1e6 * st["solve_s"] / (max(it, 1) * row["n_dof"])
    del D, uf, S, sb, sf, vm, U, u_full, nodes, elements, flags
    gc.collect()
    return row


def _done(f):
    if not os.path.exists(f):
        return None
    with open(f) as fh:
        r = json.load(fh)
    return r if (r.get("ok") is not None or r.get("failed") or r.get("skipped")) else None


def _attempts(d, name):
    f = os.path.join(d, f"attempts_{name}.json")
    if not os.path.exists(f):
        return f, []
    with open(f) as fh:
        return f, json.load(fh)


def data(idx, log=print):
    import gc
    P = plan()
    cls, c = data_index(P, idx)
    its = items(P, cls)[c * P["chunk"]:(c + 1) * P["chunk"]]
    d = os.path.join(OUT, cls)
    os.makedirs(d, exist_ok=True)
    hours = float(os.environ.get("LSD_HOURS", 22))
    import gmsh, pyamg, scipy.sparse, skfem, torch                       # noqa: F401
    t_start = time.time()
    tag = " TEST MODE" if P.get("test_mode") else ""
    log(f"LSD data {idx}{tag}: {cls}, chunk {c} ({its[0][0]} {its[0][1]} .. {its[-1][0]} {its[-1][1]}), level "
        f"{P['levels'][cls]}, budget {hours} h, memory limit {_mem_limit(P, cls):.1f} GB, host {os.uname().nodename}, "
        f"plan md5 {prereg_md5()[:8]}")
    pc = P["pilot"][cls]
    walls, counts = [], {"ok": 0, "failed": 0, "skipped": 0, "not_ok": 0, "before": 0, "left": 0}
    for j, (split, k, p) in enumerate(its):
        name = f"{split}_{k:03d}"
        f = os.path.join(d, name + ".json")
        r = _done(f)
        if r is not None and r.get("skipped"):              # retried when it fits now: resident memory of this job
            _trim()                                         # (after malloc_trim) + the sample's own increment
            now = (_vmrss_gb() + r["mem_inc_GB"]) if "mem_inc_GB" in r else r.get("mem_pred_GB", float("inf"))
            if now <= _mem_limit(P, cls):
                log(f"{name}: skipped before ({r['skipped']}); predicted now {now:.1f} GB <= limit "
                    f"{_mem_limit(P, cls):.1f} GB: solved")
                r = None
            else:
                counts["skipped"] += 1
                log(f"{name}: SKIPPED (still: predicted now {now:.1f} GB > limit {_mem_limit(P, cls):.1f} GB; "
                    f"before: {r['skipped']})")
                continue
        if r is not None:
            counts["before"] += 1
            log(f"{name}: done before ({'ok' if r.get('ok') else r.get('failed') or r.get('skipped') or 'not ok'})")
            continue
        fa, att = _attempts(d, name)
        if len(att) >= MAX_ATTEMPTS:
            row = {"body": cls, "split": split, "k": k, "params": [float(x) for x in p], "level": P["levels"][cls],
                   "failed": f"{len(att)} attempts did not finish (memory or file error, or the job was killed)",
                   "attempts": att, "prereg_md5": prereg_md5(), "test_mode": bool(P.get("test_mode"))}
            RLS._dump(row, f)
            counts["failed"] += 1
            log(f"FAILED {name}: {len(att)} attempts did not finish")
            continue
        left = hours * 3600 - (time.time() - t_start)
        t_pred = 1.5 * max(walls) if walls else 3.0 * pc["wall_s"]
        if t_pred > left:
            counts["left"] = len(its) - j
            log(f"BUDGET: {name} not started: predicted {t_pred / 3600:.2f} h, left {left / 3600:.2f} h; "
                f"{counts['left']} samples of this chunk left. After this job has ended, resubmit this element alone "
                f"from ~/OMAR_z/Practical_Examples (stored samples are kept): "
                + bsub_data("lsd", [idx], P["rusage_MB"][cls]))
            break
        RLS._dump(att + [{"host": os.uname().nodename, "job": os.environ.get("LSB_JOBID", ""),
                          "start": time.strftime("%Y-%m-%d %H:%M:%S")}], fa)
        t0 = time.perf_counter()                            # clock time of the whole sample: setup, every load-step
        try:                                                # attempt, checks, files, C4 exact (the time guard's walls)
            row = solve_sample(P, cls, split, k, p, log, d)
        except (MemoryError, OSError) as e:
            log(f"{name}: attempt {len(att) + 1} stopped ({type(e).__name__}: {str(e)[:200]})")
            gc.collect()
            continue
        row["wall_s"] = time.perf_counter() - t0
        RLS._dump(row, f)
        if row.get("skipped"):
            RLS._dump(att, fa)                              # a memory skip does not use up an attempt
            counts["skipped"] += 1
            log(f"{name}: SKIPPED ({row['skipped']})")
            continue
        walls.append(row["wall_s"])
        if row.get("failed"):
            counts["failed"] += 1
            log(f"FAILED {name}: {row['failed']}")
            continue
        counts["ok" if row["ok"] else "not_ok"] += 1
        bad = [kk for kk, v in row["checks"].items() if not v]
        log(("" if row["ok"] else "FAILED check ") + f"{name}: {row['n_dof']:,} unknowns, {row['wall_s']:.0f} s (Newton {row['cpu']['newton_s']:.0f} s, "
            f"{row['cpu']['load_steps']} load steps), peak {row.get('peak_sample_GB') or row['peak_rss_GB']:.1f} GB, "
            f"min J {row['min_J']:.2f}"
            + (f", exact error {row['exact_rel_L2']:.2e}" if "exact_rel_L2" in row else "")
            + (" OK" if row["ok"] else f" NOT OK: {bad}"))
    log(f"JOB LSD data {idx} {cls} chunk {c} finished{tag}: {counts}, {(time.time() - t_start) / 3600:.2f} h")
    return counts


def spot(idx, log=print):
    from omar_pfem.verification_agent import ls_compare as LC
    from omar_pfem.verification_agent import no_zoo3d as Z
    import gc
    P = plan()
    cls, k = spot_index(P, idx)
    level = int(P["levels"][cls])
    fine = int(P["spot_factor"]) * level
    hours = float(os.environ.get("LSD_HOURS", 22))
    limit = float(os.environ.get("LSD_MEM_GB") or P["spot_mem_guard_GB"])
    d = os.path.join(SPOT, cls)
    os.makedirs(d, exist_ok=True)
    out = os.path.join(d, f"test_{k:03d}.json")
    if os.path.exists(out):
        with open(out) as fh:
            r = json.load(fh)
        log(f"spot {idx} {cls} test {k}: done before (d = {r.get('d_n_2n')})")
        return r
    import gmsh, pyamg, scipy.sparse, skfem, torch                       # noqa: F401
    t_start = time.time()
    tag = " TEST MODE" if P.get("test_mode") else ""
    p = [float(x) for x in items(P, cls)[k][2]]
    assert items(P, cls)[k][:2] == ("test", k)
    prob = Z.make(Z.CLASSES3D[cls]["description"](p))
    grading = RLS.grading_of(prob)
    log(f"LSD spot {idx}{tag}: {cls} test {k}, levels {level} and {fine}, budget {hours} h, memory limit {limit:.1f} GB, "
        f"host {os.uname().nodename}")
    row = {"body": cls, "k": k, "params": p, "level": level, "fine_level": fine, "grading": grading,
           "host": os.uname().nodename, "prereg_md5": prereg_md5(), "test_mode": bool(P.get("test_mode"))}
    fa, att = _attempts(d, f"test_{k:03d}")                # as data(): at most 2 attempts (killed, memory, files)
    if len(att) >= MAX_ATTEMPTS:
        row.update({"failed": f"{len(att)} attempts did not finish (memory or file error, or the job was killed)",
                    "attempts": att})
        RLS._dump(row, out)
        log(f"FAILED spot {idx}: {row['failed']}")
        return row
    RLS._dump(att + [{"host": os.uname().nodename, "job": os.environ.get("LSB_JOBID", ""),
                      "start": time.strftime("%Y-%m-%d %H:%M:%S")}], fa)
    t0 = time.perf_counter()
    Sc = RLS.setup(prob, level, grading)
    row["n_dof"] = int(Sc["b"].N)
    row["checksum"] = RLS._checksum(Sc)
    fd = os.path.join(OUT, cls, f"test_{k:03d}")
    uc = None
    if os.path.exists(fd + ".json") and os.path.exists(fd + ".npz"):
        with open(fd + ".json") as fh:
            rd = json.load(fh)
        if rd.get("ok") and rd.get("checksum") == row["checksum"]:
            with np.load(fd + ".npz") as z:
                uc = z["u"].reshape(-1).copy()
            row["level_n_from"] = "data file"
    if uc is None:
        D, uf, st = RLS._cpu_solve(Sc, lambda m: log("  " + m))
        if uf is None:
            T = _transient(st["failed"])
            if T:                                          # out of memory / disk full: an attempt, as in data()
                raise T(f"level {level}: Newton: {st['failed']}")
            row["failed"] = f"level {level}: Newton: {st['failed']}"
            RLS._dump(row, out)
            log(f"FAILED spot {idx}: {row['failed']}")
            return row
        uc = D.full(uf, 1.0).numpy()
        row["level_n_from"] = "solved here"
        row["level_n_newton_s"] = st["newton_s"]
        del D, uf
    row["level_n_s"] = time.perf_counter() - t0
    surf = RLS.surface(Sc, uc, np.zeros(Sc["msh"].t.shape[1]))
    Lc = RLS._light(Sc)
    del Sc
    gc.collect()
    pc = P["pilot_check"][cls]
    scale = row["n_dof"] / P["pilot"][cls]["n_dof"]
    t_pred = 3.0 * pc["wall_s"] * scale ** RLS.TIME_EXP
    m_pred = pc["peak_GB"] * scale
    left = hours * 3600 - (time.time() - t_start)
    row.update({"t_pred_s": t_pred, "mem_pred_GB": m_pred})
    if t_pred > left or m_pred > limit:
        row["not_started"] = (f"level {fine}: predicted {t_pred / 3600:.1f} h (left {left / 3600:.1f} h), "
                              f"{m_pred:.1f} GB (limit {limit:.1f} GB)")
        RLS._dump(att, fa)                                  # a guard stop does not use up an attempt
        RLS._dump(row, os.path.join(d, f"stop_test_{k:03d}.json"))
        log(f"spot {idx}: NOT STARTED ({row['not_started']})")
        return row
    t0 = time.perf_counter()
    Sf = RLS.setup(prob, fine, grading)
    row["fine_n_dof"] = int(Sf["b"].N)
    row["fine_setup_s"] = time.perf_counter() - t0
    if row["fine_n_dof"] <= row["n_dof"]:
        raise RuntimeError(f"spot: level {fine} has {row['fine_n_dof']} unknowns, not more than level {level}")
    m_fine = pc["peak_GB"] * row["fine_n_dof"] / pc["n_dof"]   # the memory guard again, with the actual unknowns
    row["fine_mem_pred_GB"] = m_fine
    if m_fine > limit:
        row["not_started"] = (f"level {fine} solve: {row['fine_n_dof']:,} unknowns after its setup, predicted "
                              f"{m_fine:.1f} GB (limit {limit:.1f} GB)")
        RLS._dump(att, fa)
        RLS._dump(row, os.path.join(d, f"stop_test_{k:03d}.json"))
        log(f"spot {idx}: NOT STARTED ({row['not_started']})")
        return row
    D, uf, st = RLS._cpu_solve(Sf, lambda m: log("  " + m))
    row["fine_cpu"] = st
    if uf is None:
        T = _transient(st["failed"])
        if T:
            raise T(f"level {fine}: Newton: {st['failed']}")
        row["failed"] = f"level {fine}: Newton: {st['failed']}"
        row["peak_rss_GB"] = RLS._rss_gb()
        RLS._dump(row, out)
        log(f"FAILED spot {idx}: {row['failed']}")
        return row
    ufull = D.full(uf, 1.0).numpy()
    del D, uf
    gc.collect()
    t0 = time.perf_counter()
    c = LC.rel_l2_difference(Lc, uc, Sf, ufull)
    c["seconds"] = time.perf_counter() - t0
    row["diff"] = c
    row["d_n_2n"] = c["rel_L2"]
    row["pass"] = c["rel_L2"] <= P["criterion"]
    Uf, sbf = LC.nodal3(Sf, ufull)
    vf, stat = LC.Locator(sbf).evaluate(Uf, surf["xyz"].astype(float))
    RLS._savez(os.path.join(d, f"test_{k:03d}.npz"), True, xyz=surf["xyz"], tri=surf["tri"], u_n=surf["u"],
               u_2n=vf.astype(np.float32))
    row["surface_outside"] = int(stat["outside"])
    row["peak_rss_GB"] = RLS._rss_gb()
    row["wall_s"] = time.time() - t_start
    RLS._dump(row, out)
    log(f"JOB LSD spot {idx} {cls} test {k} finished{tag}: {row['n_dof']:,} and {row['fine_n_dof']:,} unknowns, "
        f"d({level},{fine}) = {row['d_n_2n']:.2e} ({'pass' if row['pass'] else 'FAIL'}), peak {row['peak_rss_GB']:.1f} GB, "
        f"{row['wall_s'] / 3600:.2f} h")
    return row


def precheck():
    """round_ls's CPU precheck (imports, CPU-AMG against PARDISO), then the plan, the index mapping and the disk."""
    RLS.precheck("cpu")
    P = plan()
    from omar_pfem.verification_agent import no_zoo3d as Z
    for cls in P["levels"]:
        if cls not in Z.CLASSES3D:
            print(f"PRECHECK FAILED: unknown body {cls}")
            sys.exit(1)
    for name, ref in P["function_source_md5"].items():     # the stored boundary flags: the tested functions only
        try:
            got = source_md5(name)
        except Exception as e:                             # noqa: BLE001
            print(f"PRECHECK FAILED: the source of {name} cannot be read ({type(e).__name__}: {str(e)[:200]})")
            sys.exit(1)
        if got != ref:
            print(f"PRECHECK FAILED: {name} on this cluster differs from the tested function (source md5 {got[:8]}, "
                  f"plan {ref[:8]}): the stored boundary flags would not be those of round Z3; send this output")
            sys.exit(1)
    print(f"precheck LSD: boundary-flag functions identical to the tested ones ({', '.join(P['function_source_md5'])})")
    import gmsh
    same = []
    for cls, ref in P["mesh_identity_level4"].items():       # this host meshes as the pilot's hosts did
        prob = RLS.problem(cls)
        S = RLS.setup(prob, 4, RLS.grading_of(prob))
        same.append(f"{cls[:2]} {'same' if int(S['b'].N) == ref['n_dof'] else 'DIFFERENT'} ({int(S['b'].N)} vs {ref['n_dof']} "
                    f"unknowns{', same nodes' if RLS._checksum(S) == ref['checksum'] else ''})")
    print(f"precheck LSD mesh at level 4 against the pilot (gmsh {gmsh.__version__}): " + "; ".join(same))
    free = shutil.disk_usage(HERE).free / 1e9
    need = float(P.get("disk_min_GB", 0))
    print(f"precheck LSD: plan md5 {prereg_md5()[:8]}{' TEST MODE' if P.get('test_mode') else ''}, "
          f"{n_data(P)} data elements, {len(spot_list(P))} spot elements, disk free {free:.0f} GB")
    if free < need:
        print(f"PRECHECK FAILED: {free:.0f} GB free on the disk, {need:.0f} GB needed")
        sys.exit(1)


def show_map():
    P = plan()
    nc = n_chunks(P)
    for i in range(1, n_data(P) + 1):
        cls, c = data_index(P, i)
        its = items(P, cls)[c * P["chunk"]:(c + 1) * P["chunk"]]
        if i % nc == 1 or nc == 1 or i % nc == 0:
            print(f"data {i:3d}: {cls}, chunk {c:2d}: {its[0][0]} {its[0][1]} .. {its[-1][0]} {its[-1][1]} ({len(its)})")
    for i, (cls, k) in enumerate(spot_list(P), 1):
        print(f"spot {i:3d}: {cls}, test {k}, levels {P['levels'][cls]} and {int(P['spot_factor']) * P['levels'][cls]}")
    print("submission (from ~/OMAR_z/Practical_Examples; the spot checks wait until lsdf has ended):")
    for line in bsub_lines(P):
        print("  " + line)


def _rows(cls):
    d = os.path.join(OUT, cls)
    R = []
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith(".json") and (f.startswith("test_") or f.startswith("train_")):
                with open(os.path.join(d, f)) as fh:
                    R.append(json.load(fh))
    return R


def score():
    P = plan()
    if P.get("test_mode"):
        raise SystemExit("STOP: LSD_TEST is set; the score counts only real runs")
    md5 = prereg_md5()
    out = {"round": "LSD", "prereg_md5": md5, "criterion": P["criterion"], "bodies": {}, "spot": [], "criteria": {},
           "amendments": amendments()}
    for a in out["amendments"]:
        print(f"AMENDMENT ({a['utc']}, {a['label']}): {a['text']}")
    total = sum(n for _, n, _ in P["splits"])
    need = math.ceil(P["min_ok_fraction"] * total)
    for cls in P["levels"]:
        R = _rows(cls)
        bad = [r for r in R if r.get("test_mode") or r.get("prereg_md5") != md5]
        if bad:
            raise SystemExit(f"STOP: {len(bad)} {cls} files from a test run or another plan")
        ok = [r for r in R if r.get("ok")]
        W = [r["wall_s"] for r in ok]
        B = {"level": P["levels"][cls], "stored": len(R), "ok": len(ok), "need_ok": need, "of": total,
             "failed": [[r["split"], r["k"], r["failed"]] for r in R if r.get("failed")],
             "skipped": [[r["split"], r["k"], r["skipped"]] for r in R if r.get("skipped")],
             "not_ok": [[r["split"], r["k"], [kk for kk, v in r["checks"].items() if not v]] for r in R
                        if r.get("ok") is False],
             "missing": total - len(R)}
        if ok:
            N = [r["n_dof"] for r in ok]
            B.update({"n_dof_min": min(N), "n_dof_max": max(N), "n_dof_mean": float(np.mean(N)),
                      "wall_s_median": float(np.median(W)), "wall_s_max": max(W), "wall_s_total": float(sum(W)),
                      "peak_GB_max": max(r["peak_rss_GB"] for r in ok),
                      "peak_not_reset": sum(r.get("peak_reset") is not True for r in ok),
                      "load_steps": {str(s): sum(r["cpu"]["load_steps"] == s for r in ok) for s in (1, 2, 4, 8, 16)},
                      "hosts": sorted({r["host"] for r in ok}),
                      "krylov_rate_us_median": float(np.median([r["krylov_rate_us"] for r in ok])),
                      "krylov_rate_us_max": max(r["krylov_rate_us"] for r in ok)})
            if cls == C4:
                E = [r["exact_rel_L2"] for r in ok if "exact_rel_L2" in r]
                B.update({"exact_rel_L2_max": max(E) if E else None, "exact_rel_L2_median": float(np.median(E)) if E else None,
                          "exact_over_criterion": sum(e > P["criterion"] for e in E)})
        out["bodies"][cls] = B
    for cls, k in spot_list(P):
        f = os.path.join(SPOT, cls, f"test_{k:03d}.json")
        if os.path.exists(f):
            with open(f) as fh:
                r = json.load(fh)
            if r.get("test_mode") or r.get("prereg_md5") != md5:
                raise SystemExit(f"STOP: spot file {f} from a test run or another plan")
            fd = os.path.join(OUT, cls, f"test_{k:03d}.json")
            rd = {}
            if os.path.exists(fd):
                with open(fd) as fh:
                    rd = json.load(fh)
            out["spot"].append({"body": cls, "k": k, "d_n_2n": r.get("d_n_2n"), "pass": r.get("pass"),
                                "failed": r.get("failed"), "n_dof": r.get("n_dof"), "fine_n_dof": r.get("fine_n_dof"),
                                "level_n_from": r.get("level_n_from"), "checksum": r.get("checksum"),
                                "data_checksum": rd.get("checksum"), "data_ok": bool(rd.get("ok")),
                                "label_verified": bool(rd.get("ok") and r.get("checksum") is not None
                                                       and r.get("checksum") == rd.get("checksum"))})
        else:
            stop = os.path.join(SPOT, cls, f"stop_test_{k:03d}.json")
            out["spot"].append({"body": cls, "k": k, "d_n_2n": None, "pass": None,
                                "not_started": os.path.exists(stop), "level_n_from": None, "label_verified": False})
    C = out["criteria"]
    for cls, B in out["bodies"].items():
        if B["ok"] >= need:
            C[f"LSD1 {cls}"] = "PASS"
        elif B["ok"] + B["missing"] + len(B["skipped"]) < need:      # memory-skipped samples are not final
            C[f"LSD1 {cls}"] = "FAIL"
        else:
            C[f"LSD1 {cls}"] = "INCOMPLETE"
    if C4 in out["bodies"]:
        B = out["bodies"][C4]
        if B.get("exact_over_criterion"):
            C["LSD2 C4 exact error"] = "FAIL"
        elif B["missing"] == 0 and not B["skipped"] and B["ok"] > 0:
            C["LSD2 C4 exact error"] = "PASS"
        else:
            C["LSD2 C4 exact error"] = "INCOMPLETE"
    for cls in P["spot_samples"]:
        S = [s for s in out["spot"] if s["body"] == cls]
        if any(s["pass"] is False for s in S):
            C[f"LSD3 {cls} spot checks"] = "FAIL"
        elif all(s["pass"] for s in S):
            C[f"LSD3 {cls} spot checks"] = "PASS"
        else:
            C[f"LSD3 {cls} spot checks"] = "INCOMPLETE"
    for cls in P["levels"]:
        v = [C[f"LSD1 {cls}"]] + ([C["LSD2 C4 exact error"]] if cls == C4 else [C.get(f"LSD3 {cls} spot checks", "INCOMPLETE")])
        out["bodies"][cls]["verdict"] = ("verified labels" if all(x == "PASS" for x in v)
                                         else "not verified" if any(x == "FAIL" for x in v) else "incomplete")
    RLS._dump(out, SCORE)
    print(json.dumps(out["criteria"], indent=1))
    for cls, B in out["bodies"].items():
        print(f"{cls}: {B['ok']}/{B['of']} ok, {len(B['failed'])} failed, {len(B['skipped'])} skipped (not final), "
              f"{B['missing']} missing -> {B['verdict']}"
              + (f"; peak memory of {B['peak_not_reset']} ok samples NOT reset (job's cumulative peak)"
                 if B.get("peak_not_reset") else ""))
    for s in out["spot"]:
        print(f"spot {s['body'][:2]} test {s['k']}: d(n, 2n) = {s['d_n_2n']}, pass {s['pass']}, level n from "
              f"{s['level_n_from']}, label_verified {s['label_verified']}"
              + (f", failed: {s['failed'][:120]}" if s.get("failed") else "")
              + (", not started (guard)" if s.get("not_started") else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["precheck", "map", "data", "spot", "score"])
    ap.add_argument("idx", nargs="?", type=int)
    a = ap.parse_args(argv)
    if a.what == "precheck":
        precheck()
    elif a.what == "map":
        show_map()
    elif a.what == "data":
        if a.idx is None:
            raise SystemExit("STOP: data needs the array index")
        data(a.idx, log=lambda m: print(m, flush=True))
    elif a.what == "spot":
        if a.idx is None:
            raise SystemExit("STOP: spot needs the array index")
        spot(a.idx, log=lambda m: print(m, flush=True))
    else:
        score()


if __name__ == "__main__":
    main()
