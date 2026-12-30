"""Round LS (large-scale study, 3D), PILOT (30 Dec 2026; ls_pilot_preregistration.json, transfer/LS_PLAN.md).

Finite elements only, no operator yet. For each of the six 3D bodies of round Z3 (no_zoo3d.CLASSES3D), one sample at
the corner of its parameter box with the largest loads and features (every parameter at its upper bound, Poisson's
ratio at its lower bound; the corner of ls_solver.check) is solved on a ladder of mesh levels n = 4, 6, 8, 12, 16, 24,
32, 48, 64 (h = L / n; graded toward the singular edges with g = 2.5 where general3d finds any, as general3d.verify
does; the extruded plate T1 is uniform) until the time or memory budget of the job is reached. Per level:

  * the setup of the discrete problem (the 3D solver's own: mesh, basis, Dirichlet DOFs, loads; fem_fast3d.setup_of);
  * the CPU solve by Newton with algebraic multigrid (ls_solver: equal to the 3D solver to 1e-14 on small levels),
    timed, with Newton and CG iterations and the peak resident memory;
  * the GPU solve by Newton with cuDSS (fem_fast3d.newton, analysis reused; tangent assembled in element chunks), timed,
    with the peak GPU memory, as long as it fits; its solution must agree with the CPU one (relative <= 1e-6), else
    the level is flagged;
  * the strain energy and the relative L2 difference to the previous level and to level n/2 (ls_compare; the 2D
    platform's reference criterion is d(n/2, n) <= 1e-4);
  * for figures: the boundary surface (corner nodes of the boundary facets), the displacement there, the element-mean
    von Mises stress of each boundary facet, and at the end the error |u_n - u_finest| of every coarser level at the
    finest surface's nodes (ls_runs/pilot/<body>/surface_<n>.npz, small).

Guards (the job never produces a silently wrong level): before a level, its time and memory are predicted from the
previous levels (time ~ unknowns^1.2; memory: the previous peak plus 1.25 x the marginal memory per unknown of
the last two levels) and the level is not started if they exceed the remaining wall time (LS_HOURS, default 22 h)
or the memory limit (LS_MEM_GB, well below the job's rusage; default 90 % of the free memory); a Newton failure, a GPU out-of-memory or a GPU/CPU disagreement is recorded, not hidden. Resumable: finished
levels are read back (their solution from level_<n>.npz, the mesh rebuilt and checked against the stored node
checksum).

    python -m omar_pfem.verification_agent.round_ls precheck [--device cuda]      exit 3: no CUDA (requeue)
    python -m omar_pfem.verification_agent.round_ls pilot <1..6> [--device cuda] [--max_level 64]
    python -m omar_pfem.verification_agent.round_ls score                          -> ls_pilot_score.json
"""
import argparse
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "ls_runs", "pilot")
PREREG = os.path.join(HERE, "ls_pilot_preregistration.json")
LADDER = (4, 6, 8, 12, 16, 24, 32, 48, 64)
GRADING_G = 2.5
CRITERION = 1e-4
AGREE = 1e-6
TIME_EXP = 1.2


def bodies():
    from omar_pfem.verification_agent import no_zoo3d as Z
    return list(Z.CLASSES3D)


def params(cls):
    from omar_pfem.verification_agent import no_zoo3d as Z
    C = Z.CLASSES3D[cls]
    return [float(C["box"][k][0] if k == "nu" else C["box"][k][1]) for k in C["names"]]


def problem(cls):
    from omar_pfem.verification_agent import no_zoo3d as Z
    return Z.make(Z.CLASSES3D[cls]["description"](params(cls)))


def grading_of(prob):
    """{"g": 2.5} for a general3d body with singular edges (general3d.verify's rule), else None."""
    if not hasattr(prob, "singular_edges"):
        return None
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add(prob.name)
        prob._build(gmsh)
        e = prob.singular_edges(gmsh)
    finally:
        gmsh.finalize()
    return {"g": GRADING_G} if e else None


def setup(prob, n, grading):
    """The discrete problem of level n. AMENDMENT 2 (30 Dec, found on the cluster: T1 ended after 5 min, its levels
    24-64 equal to level 16): geometry3d's guards for the 15 GB machine (VERIF_MAX_DOF 450,000 unknowns, VERIF_MAX_GB
    13 GB estimated for the direct solver) raise MemoryError, which geometry3d.solve turns into a "failed" row without a
    new setup, so setup_of returned the previous level's setup. The pilot has its own memory guard, so these two limits
    are lifted here, and a setup must be new: none -> MemoryError (the ladder stops with stop_<n>.json)."""
    from omar_pfem.verification_agent import fem_fast3d as F3
    from omar_pfem.verification_agent import ls_solver as LS
    os.environ["VERIF_MAX_DOF"] = str(10 ** 12)
    os.environ["VERIF_MAX_GB"] = "1e9"
    prob.last_setup = None
    S = F3.setup_of(prob, n) if grading is None else LS._setup_graded(prob, n, grading)
    if S is None:
        raise MemoryError(f"level {n}: the 3D solver returned no setup (refused by one of its own guards)")
    return S


def c4_exact(cls="C4_hollow_sphere_pressure", mu=None, lam=None):
    """Exact displacement of C4 (one eighth of a compressible neo-Hookean hollow sphere, inner radius 1, outer Ra,
    internal dead pressure p; W = mu/2 (I1 - 3 - 2 ln J) + lam/2 (ln J)^2): the radial deformation r(R) solves
    dP_r/dR + 2 (P_r - P_t)/R = 0 with P_i = mu (l_i - 1/l_i) + lam ln J / l_i, l_r = r', l_t = r/R, J = l_r l_t^2,
    P_r(1) = -p, P_r(Ra) = 0 (scipy solve_bvp, tolerance 1e-10, residual checked). Returns u(X) for points X (m, 3)."""
    from scipy.integrate import solve_bvp
    Ra, nu, pr = params(cls)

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
        raise RuntimeError(f"c4_exact: solve_bvp failed ({sol.message})")

    def u(X):
        R = np.linalg.norm(X, axis=1)
        return X * (sol.sol(R)[0] / R - 1)[:, None]
    return u


def exact_error(S, u, uex):
    """Relative L2 error of a full DOF vector against an exact displacement, on the mesh's own quadrature."""
    from omar_pfem.verification_agent import ls_compare as LC
    U, sb = LC.nodal3(S, u)
    xq = np.transpose(sb.global_coordinates().value, (1, 2, 0)).reshape(-1, 3)
    w = sb.dx.ravel()
    vh = np.stack([sb.interpolate(U[:, c]).value.ravel() for c in range(3)], -1)
    ve = uex(xq)
    return float(np.sqrt(np.sum(w * np.sum((vh - ve) ** 2, 1)) / np.sum(w * np.sum(ve ** 2, 1))))


def _rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def _mem_limit_gb():
    if os.environ.get("LS_MEM_GB"):
        return float(os.environ["LS_MEM_GB"])
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable"):
                return 0.9 * float(line.split()[1]) / 1e6
    except OSError:
        pass
    return 8.0


MEM_MARGIN = 1.25


def _dump(obj, path):
    """JSON written atomically (a job killed while writing leaves the old file or none, never a cut-off one)."""
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)
    os.replace(tmp, path)


def _savez(path, compressed=False, **arrays):
    tmp = path[:-4] + ".tmp.npz"
    (np.savez_compressed if compressed else np.savez)(tmp, **arrays)
    os.replace(tmp, path)


def _mem_pred(rows, prev, r, base_gb):
    """Predicted peak memory (GB) of the next level, whose unknowns are about r times those of the previous one: the
    previous peak plus MEM_MARGIN x the marginal memory per unknown between the last two levels (peaks are cumulative
    maxima, so the slope is >= 0) x the new unknowns; with one level only, the growth above the baseline scaled by r."""
    N1, M1 = prev["n_dof"], prev["peak_rss_GB"]
    N2 = N1 * r
    if len(rows) >= 2:
        N0, M0 = rows[-2]["n_dof"], rows[-2]["peak_rss_GB"]
        slope = max(M1 - M0, 0.0) / max(N1 - N0, 1)
        slope = max(slope, (M1 - base_gb) / N1 * 0.5)                   # never below half the average so far
        return M1 + MEM_MARGIN * slope * (N2 - N1)
    return base_gb + MEM_MARGIN * max(M1 - base_gb, 0.0) * r


def _checksum(S):
    b = S["b"]
    x = np.ascontiguousarray(b.doflocs[:, ::max(1, b.doflocs.shape[1] // 1000)].round(9))
    return hashlib.sha256(x.tobytes()).hexdigest()[:16] + f"-{b.N}"


def energy(D, uf):
    """Strain energy sum_q w_q W(F) of the neo-Hookean density (chunked)."""
    import torch
    ue_all = D.full(uf, 1.0)[D.dofs].view(-1, 10, 3)
    I = torch.eye(3, dtype=uf.dtype)
    tot = 0.0
    for s in range(0, ue_all.shape[0], 20000):
        F = torch.einsum("eai,eqaj->eqij", ue_all[s:s + 20000], D.G[s:s + 20000]) + I
        J = torch.linalg.det(F)
        C = torch.einsum("eqki,eqkj->eqij", F, F)
        tr = C.diagonal(dim1=-2, dim2=-1).sum(-1)
        lnJ = torch.log(J)
        W = 0.5 * D.mu * (tr - 3 - 2 * lnJ) + 0.5 * D.lam * lnJ ** 2
        tot += float((W * D.w[s:s + 20000]).sum())
    return tot


def von_mises_elements(D, uf):
    """Element mean of the von Mises Cauchy stress (chunked)."""
    import torch
    ue_all = D.full(uf, 1.0)[D.dofs].view(-1, 10, 3)
    I = torch.eye(3, dtype=uf.dtype)
    out = []
    for s in range(0, ue_all.shape[0], 20000):
        F = torch.einsum("eai,eqaj->eqij", ue_all[s:s + 20000], D.G[s:s + 20000]) + I
        J = torch.linalg.det(F)
        Fit = torch.linalg.inv(F).transpose(-1, -2)
        P = D.mu * (F - Fit) + D.lam * torch.log(J)[..., None, None] * Fit
        sig = torch.einsum("eqik,eqjk->eqij", P, F) / J[..., None, None]
        dev = sig - sig.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None] * I
        vm = torch.sqrt(1.5 * (dev ** 2).sum((-1, -2)))
        w = D.w[s:s + 20000]
        out.append(((vm * w).sum(1) / w.sum(1)).numpy())
    return np.concatenate(out)


def surface(S, u, vm_el):
    """Boundary facets (corner nodes), their coordinates, the displacement at those nodes and the element-mean von
    Mises stress of the element of each facet. Mesh vertex indices (msh.t) and scalar P2 DOF indices (node i of the
    3D solver's numbering, component c at 3 i + c) are matched through the element DOFs."""
    msh = S["msh"]
    import skfem as fem
    sb = fem.Basis(msh, S["b"].elem.elem, quadrature=S["b"].quadrature)
    v2d = -np.ones(msh.p.shape[1], int)
    v2d[msh.t.ravel()] = sb.element_dofs[:4].ravel()
    bf = msh.boundary_facets()
    tri = msh.facets[:, bf].T                                          # (nf, 3) vertex indices
    el = msh.f2t[0, bf]
    verts = np.unique(tri)
    assert (v2d[verts] >= 0).all()
    remap = -np.ones(msh.p.shape[1], int)
    remap[verts] = np.arange(len(verts))
    U = np.asarray(u).reshape(-1, 3)
    dof = v2d[verts]
    assert np.allclose(sb.doflocs[:, dof], msh.p[:, verts])
    return {"xyz": msh.p[:, verts].T.copy(), "tri": remap[tri].astype(np.int32),
            "u": U[dof].astype(np.float32), "vm": vm_el[el].astype(np.float32), "vertex_ids": verts}


class _LightBasis:
    """What ls_compare.nodal3 needs of a setup's basis (the element and the quadrature), without its arrays."""

    def __init__(self, b):
        self.elem, self.quadrature = b.elem, b.quadrature


def _light(S):
    return {"msh": S["msh"], "b": _LightBasis(S["b"])}


DISPLAY_LEVEL = 8
MAX_SURF_TRI = 400000


def _display_update(d, keep, log):
    """Values of every kept level at the boundary vertices of the display level (DISPLAY_LEVEL; display.npz), for the
    error maps |u_m - u_finest| of the figures (all levels on one small surface)."""
    from omar_pfem.verification_agent import ls_compare as LC
    f = os.path.join(d, "display.npz")
    if os.path.exists(f):
        z = dict(np.load(f))
    elif DISPLAY_LEVEL in keep and os.path.exists(os.path.join(d, f"surface_{DISPLAY_LEVEL}.npz")):
        s = np.load(os.path.join(d, f"surface_{DISPLAY_LEVEL}.npz"))
        z = {"xyz": s["xyz"], "tri": s["tri"]}
    else:
        return
    for m, (Sm, um) in keep.items():
        if f"u_{m}" in z:
            continue
        Um, sbm = LC.nodal3(Sm, um)
        v, st = LC.Locator(sbm).evaluate(Um, z["xyz"].astype(float))
        z[f"u_{m}"] = v.astype(np.float32)
        log(f"  display surface: level {m} evaluated at {len(v)} vertices (outside {st['outside']}, "
            f"smallest barycentric {st['smallest_barycentric']:.1e})")
    _savez(f, True, **z)


def _cpu_solve(S, log):
    from omar_pfem.verification_agent import fem_fast3d as F3
    from omar_pfem.verification_agent import ls_solver as LS
    D = F3.Discretisation3D(S, "cpu")
    last = None
    for steps in (1, 2, 4, 8, 16):
        try:
            t0 = time.perf_counter()
            uf, st = LS.newton_amg(D, S, steps, log=log)
            st.update({"load_steps": steps, "newton_s": time.perf_counter() - t0})
            return D, uf, st
        except RuntimeError as e:
            last = str(e)
            log(f"  CPU: {steps} load steps failed: {last}")
    return D, None, {"failed": last}


def _gpu_solve(S, log):
    import torch
    from omar_pfem.verification_agent import fem_fast3d as F3
    from omar_pfem.verification_agent import ls_solver as LS
    import datetime
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    res = {"t_start_local": datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S")}     # nvidia-smi's clock and format
    try:
        D = F3.Discretisation3D(S, "cuda")
        D.tangent_values = lambda uu, fr: LS.tangent_values_chunked(D, uu, fr)     # same values, less memory
        cls_res = type(D).residual

        def residual_checked(uu, fr):
            r = cls_res(D, uu, fr)
            if not bool(torch.isfinite(r).all()):          # cuDSS Newton would otherwise factorise NaN matrices
                raise FloatingPointError("non-finite residual (inverted elements)")
            return r
        D.residual = residual_checked
        tried = []
        for steps in (1, 2, 4, 8, 16, 32):
            for s in range(0, steps + 1):
                D.load(s / steps)
            if not bool(torch.isfinite(cls_res(D, torch.zeros(D.m, dtype=torch.float64, device=D.device), 1 / steps)).all()):
                tried.append(f"{steps}: start inverted")
                continue
            try:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                uf, gst = F3.newton(D, steps, gpu=True)
                torch.cuda.synchronize()
                res.update({"newton_s": time.perf_counter() - t0, "load_steps": steps,
                            "newton_iters": [int(g.get("n_newton_iters", -1)) for g in gst],
                            "u_full": D.full(uf, 1.0).cpu().numpy()})
                break
            except (RuntimeError, FloatingPointError) as e:
                if "out of memory" in str(e).lower():
                    raise
                tried.append(f"{steps}: {str(e)[:120]}")
                log(f"  GPU: {steps} load steps failed: {str(e)[:200]}")
        else:
            res["failed"] = "no convergence with up to 32 load steps"
        res["tried"] = tried
    except Exception as e:                       # cuDSS (nvmath) errors are not RuntimeErrors; recorded, not hidden
        msg = f"{type(e).__name__}: {str(e)[:300]}"
        res["failed"] = msg
        res["oom"] = any(k in msg.lower() for k in ("out of memory", "alloc", "outofmemory"))
    finally:
        res["t_end_local"] = datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S")
        res["peak_allocated_GB"] = torch.cuda.max_memory_allocated() / 1e9
        res["peak_reserved_GB"] = torch.cuda.max_memory_reserved() / 1e9
        res["device"] = torch.cuda.get_device_name(0)
        try:
            del D
        except NameError:
            pass
        torch.cuda.empty_cache()
    return res


def pilot(idx, device="cpu", max_level=64, log=print):
    from omar_pfem.verification_agent import ls_compare as LC
    cls = bodies()[idx - 1]
    d = os.path.join(OUT, cls)
    os.makedirs(d, exist_ok=True)
    hours = float(os.environ.get("LS_HOURS", 22))
    mem = _mem_limit_gb()
    t_start = time.time()
    import gmsh, pyamg, scipy.sparse, skfem, torch                       # noqa: F401  (in the baseline, not the slope)
    base_gb = _rss_gb()
    prob = problem(cls)
    grading = grading_of(prob)
    log(f"LS pilot {cls}: params {params(cls)}, grading {grading}, budget {hours} h, memory limit {mem:.1f} GB, "
        f"device {device}, host {os.uname().nodename}")
    keep = {}                                    # level -> (S, u) for the comparisons
    prev = None
    gpu_off = None
    rows = []
    for n in [m for m in LADDER if m <= max_level]:
        f = os.path.join(d, f"level_{n}.json")
        if os.path.exists(f) and os.path.exists(os.path.join(d, f"level_{n}.npz")):
            row = json.load(open(f))
            if row.get("cpu", {}).get("failed"):
                log(f"level {n}: stored as failed; the ladder stops")
                break
            if prev is not None and int(row.get("n_dof", 0)) <= int(prev["n_dof"]):
                # amendment 2: a level stored before the fix holds a coarser level's mesh; it is solved again, after
                # the time and memory guard below (its own setup could be large)
                why = (f"stored with {row.get('n_dof')} unknowns, not more than level {prev['level']} "
                       f"({prev['n_dof']}): a copy of a coarser mesh (amendment 2)")
            else:
                try:
                    S = setup(prob, n, grading)
                except (MemoryError, OSError, RuntimeError, ValueError) as e:
                    note = f"level {n}: setup failed on read-back ({type(e).__name__}: {str(e)[:300]})"
                    log(note)
                    _dump({"level": n, "setup_failed": note}, os.path.join(d, f"stop_{n}.json"))
                    break
                if _checksum(S) == row["checksum"]:
                    u = np.load(os.path.join(d, f"level_{n}.npz"))["u"]
                    keep[n] = (_light(S), u)
                    del S
                    _display_update(d, keep, log)
                    keep = {k: v for k, v in keep.items() if k >= n // 2}
                    rows.append(row)
                    prev = row
                    if row.get("gpu", {}).get("failed") or row.get("gpu", {}).get("skipped"):
                        gpu_off = gpu_off or n
                    log(f"level {n}: done before ({row['n_dof']} unknowns), read back")
                    continue
                # gmsh gave another mesh on this host: the stored solution does not belong to it, so the level is
                # solved again (coarser levels matched their own stored meshes and stay valid)
                why = f"mesh differs from the stored one ({_checksum(S)} vs {row['checksum']})"
                del S
            log(f"level {n}: {why}; solved again")
            # the stored files no longer count (score and figures read level_*.json): kept as superseded_*, so that a
            # guard stop before the new solve leaves no invalid level behind
            for nm in (f"level_{n}.json", f"level_{n}.npz", f"surface_{n}.npz"):
                if os.path.exists(os.path.join(d, nm)):
                    os.replace(os.path.join(d, nm), os.path.join(d, "superseded_" + nm))
            fd = os.path.join(d, "display.npz")
            if os.path.exists(fd):
                z = dict(np.load(fd))
                z.pop(f"u_{n}", None)
                _savez(fd, True, **z)
        if prev is not None:
            r = (n / prev["level"]) ** 3
            t_pred = (prev["cpu"]["newton_s"] * r ** TIME_EXP + prev["setup_s"] * r + prev.get("gpu", {}).get("newton_s", 0) * r ** 1.5
                      + sum(v.get("seconds", 0) for v in prev.get("diff", {}).values()) * r ** TIME_EXP)
            m_pred = _mem_pred(rows, prev, r, base_gb)
            left = hours * 3600 - (time.time() - t_start)
            if t_pred > left or m_pred > mem:
                note = (f"level {n} not started: predicted {t_pred / 3600:.1f} h (left {left / 3600:.1f} h), "
                        f"{m_pred:.0f} GB (limit {mem:.0f} GB)")
                log(note)
                _dump({"level": n, "not_started": note, "t_pred_s": t_pred, "mem_pred_GB": m_pred}, os.path.join(d, f"stop_{n}.json"))
                break
        log(f"level {n}: setup ...")
        t0 = time.perf_counter()
        try:
            S = setup(prob, n, grading)
        except (MemoryError, OSError, RuntimeError, ValueError) as e:      # e.g. gmsh, /tmp full, memory
            note = f"level {n}: setup failed ({type(e).__name__}: {str(e)[:300]})"
            log(note)
            _dump({"level": n, "setup_failed": note}, os.path.join(d, f"stop_{n}.json"))
            break
        t_setup = time.perf_counter() - t0
        if prev is not None and int(S["b"].N) <= int(prev["n_dof"]):           # amendment 2: never a coarser mesh again
            note = (f"level {n}: setup has {int(S['b'].N)} unknowns, not more than level {prev['level']} "
                    f"({prev['n_dof']}); the ladder stops")
            log(note)
            _dump({"level": n, "setup_failed": note}, os.path.join(d, f"stop_{n}.json"))
            break
        D, uf, st = _cpu_solve(S, lambda m: log("  " + m))
        row = {"body": cls, "level": n, "params": params(cls), "grading": grading, "n_dof": int(D.N), "n_free": int(D.m),
               "elements": int(S["msh"].t.shape[1]), "setup_s": t_setup, "checksum": _checksum(S),
               "host": os.uname().nodename, "cpu": {k: v for k, v in st.items()}}
        if uf is None:
            row["peak_rss_GB"] = _rss_gb()
            _dump(row, f)
            log(f"level {n}: CPU Newton failed ({st['failed']}); the ladder stops")
            break
        u = D.full(uf, 1.0).numpy()
        row["energy"] = energy(D, uf)
        row["peak_rss_GB"] = _rss_gb()
        vm = von_mises_elements(D, uf)
        del D, uf
        import gc
        gc.collect()
        if device.startswith("cuda") and gpu_off is None:
            g = _gpu_solve(S, lambda m: log("  " + m))
            if "u_full" in g:
                ug = g.pop("u_full")
                g["rel_diff_to_cpu"] = float(np.linalg.norm(ug - u) / np.linalg.norm(u))
                g["agree"] = g["rel_diff_to_cpu"] <= AGREE
            if g.get("failed"):
                gpu_off = n                      # larger levels would fail too (and a CUDA error can be sticky)
            row["gpu"] = g
        elif gpu_off is not None:
            row["gpu"] = {"skipped": f"GPU failed at level {gpu_off}"}
        # differences to coarser levels
        row["diff"] = {}
        for m in (prev["level"] if prev else None, n // 2 if n // 2 in LADDER else None):
            if m is not None and m in keep:
                Sc, uc = keep[m]
                t0 = time.perf_counter()
                c = LC.rel_l2_difference(Sc, uc, S, u)
                c["seconds"] = time.perf_counter() - t0
                row["diff"][str(m)] = c
        if str(n // 2) in row["diff"]:
            row["criterion_n2_n"] = {"value": row["diff"][str(n // 2)]["rel_L2"], "pass": row["diff"][str(n // 2)]["rel_L2"] <= CRITERION}
        if cls == "C4_hollow_sphere_pressure":           # an exact solution exists: the true error of every level
            try:
                t0 = time.perf_counter()
                row["exact_rel_L2"] = exact_error(S, u, c4_exact(cls, float(S["mu"]), float(S["lam"])))
                row["exact_s"] = time.perf_counter() - t0
            except (RuntimeError, MemoryError) as e:
                row["exact_failed"] = str(e)[:300]
        _savez(os.path.join(d, f"level_{n}.npz"), u=u)
        sf = surface(S, u, vm)
        row["surface_triangles"] = int(len(sf["tri"]))
        if len(sf["tri"]) <= MAX_SURF_TRI:
            _savez(os.path.join(d, f"surface_{n}.npz"), True, **sf)
        del sf
        row["wall_s_since_start"] = time.time() - t_start
        _dump(row, f)
        log(f"level {n}: {row['n_dof']:,} unknowns, CPU {st['newton_s']:.0f} s ({st['load_steps']} load steps, Newton "
            f"{st['newton_iters']}, CG {st['krylov_iters']}), peak {row['peak_rss_GB']:.1f} GB"
            + (f", GPU {row['gpu'].get('newton_s', float('nan')):.1f} s ({row['gpu'].get('failed', 'ok')}, "
               f"{row['gpu']['peak_reserved_GB']:.1f} GB, diff {row['gpu'].get('rel_diff_to_cpu', float('nan')):.1e})"
               if "peak_reserved_GB" in row.get("gpu", {}) else "")
            + "".join(f", d({m},{n}) = {v['rel_L2']:.2e}" for m, v in row["diff"].items()))
        keep[n] = (_light(S), u)
        _display_update(d, keep, log)
        keep = {k: v for k, v in keep.items() if k >= n // 2}             # older levels are no longer compared
        rows.append(row)
        prev = row
        del S
    log(f"JOB LS pilot {cls} finished: levels {[r['level'] for r in rows]}, {(time.time() - t_start) / 3600:.2f} h")
    return rows


def precheck(device="cpu"):
    """Imports, CUDA (exit 3 if missing: LSF requeues), and a small CPU-AMG against PARDISO solve (exit 1 if wrong)."""
    import importlib
    for m in ("gmsh", "pyamg", "pypardiso", "skfem", "torch", "meshio"):
        importlib.import_module(m)
    if device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            print(f"PRECHECK FAILED on {os.uname().nodename}: no CUDA device")
            sys.exit(3)
        importlib.import_module("omar_pfem.verification_agent.cudss_newton")
    from omar_pfem.verification_agent import ls_solver as LS
    from omar_pfem.verification_agent import no_zoo3d as Z
    C = Z.CLASSES3D["C2_cube_spherical_cavity"]
    p = [C["box"][k][1] if k != "nu" else C["box"][k][0] for k in C["names"]]
    prob = Z.make(C["description"](p))
    Z._solve_level(prob, 3)
    u_ref = prob.last_solution["u"]
    u, S, st = LS.solve(prob, 3)
    dd = float(np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref))
    ok = dd <= 1e-8
    print(f"precheck on {os.uname().nodename}: CPU-AMG vs PARDISO {dd:.1e} -> {'OK' if ok else 'FAILED'}")
    if not ok:
        sys.exit(1)                                      # the code or the environment: the same on every host
    if device.startswith("cuda"):
        g = _gpu_solve(S, print)
        gok = "u_full" in g and float(np.linalg.norm(g["u_full"] - u) / np.linalg.norm(u)) <= AGREE
        print(f"precheck GPU on {os.uname().nodename}: {g.get('device')}, {g.get('failed', 'ok')} -> {'OK' if gok else 'FAILED'}")
        if not gok:
            sys.exit(3)                                  # this host's GPU, CUDA or cuDSS: LSF requeues elsewhere


def refined_levels(R, excluded):
    """Amendment 2: the levels (sorted by level) whose unknowns grow along the ladder; a level with no more unknowns
    than the level before it holds a coarser mesh (stored before the fix) and is left out, its level put in excluded."""
    keep = []
    for r in R:
        if keep and int(r["n_dof"]) <= int(keep[-1]["n_dof"]):
            excluded.append(r["level"])
        else:
            keep.append(r)
    return keep


def score():
    pre = json.load(open(PREREG))
    rows, not_refined = {}, {}
    for cls in bodies():
        rows[cls] = refined_levels(sorted((json.load(open(f)) for f in __import__("glob").glob(
            os.path.join(OUT, cls, "level_*.json"))), key=lambda r: r["level"]), not_refined.setdefault(cls, []))
    out = {"preregistration_frozen": pre["frozen_utc"], "per_body": {}, "hypotheses": {}}
    for cls, R in rows.items():
        ok = [r for r in R if not r["cpu"].get("failed")]
        out["per_body"][cls] = {
            "excluded_not_refined": not_refined[cls],
            "levels": [r["level"] for r in ok], "n_dof": [r["n_dof"] for r in ok],
            "cpu_s": [r["cpu"]["newton_s"] for r in ok], "peak_rss_GB": [r["peak_rss_GB"] for r in ok],
            "max_cg": [max(r["cpu"]["krylov_iters"]) for r in ok],
            "gpu_s": [r.get("gpu", {}).get("newton_s") for r in ok],
            "gpu_GB": [r.get("gpu", {}).get("peak_reserved_GB") for r in ok],
            "gpu_agree": [r.get("gpu", {}).get("agree") for r in ok],
            "criterion": [(r["level"], r["criterion_n2_n"]["value"]) for r in ok if "criterion_n2_n" in r],
            "cpu_failed_at": [r["level"] for r in R if r["cpu"].get("failed")]}
    H = pre["hypotheses_and_predictions"]
    pb = out["per_body"]

    def verdict(name, val, cond, detail):
        out["hypotheses"][name] = {"value": val, "verdict": None if cond is None else ("TRUE" if cond else "FALSE"),
                                   "detail": detail}
    done = [c for c in pb if pb[c]["levels"]]
    verdict("LSP1_newton_amg_converges", sum(not pb[c]["cpu_failed_at"] for c in done), len(done) == 6 and all(not pb[c]["cpu_failed_at"] for c in done),
            "bodies without a CPU Newton failure on the attempted ladder")
    mx = max((max(pb[c]["max_cg"]) for c in done), default=None)
    verdict("LSP2_cg_iterations", mx, None if mx is None else mx <= 100, "largest CG iteration count of any Newton step")
    big = {c: max(pb[c]["n_dof"]) for c in done}
    verdict("LSP3_million", sum(v >= 1e6 for v in big.values()), None if len(done) < 6 else sum(v >= 1e6 for v in big.values()) >= 4,
            "bodies solved at >= 1,000,000 unknowns")
    gfit = {c: max([n for n, g, a in zip(pb[c]["n_dof"], pb[c]["gpu_s"], pb[c]["gpu_agree"]) if g is not None and a] or [0]) for c in done}
    verdict("LSP4_gpu_million", sum(v >= 1e6 for v in gfit.values()), None if len(done) < 6 else sum(v >= 1e6 for v in gfit.values()) >= 3,
            "bodies whose GPU solve fitted and agreed at >= 1,000,000 unknowns")
    agree = [a for c in done for a in pb[c]["gpu_agree"] if a is not None]
    verdict("LSP5_gpu_agrees", f"{sum(agree)}/{len(agree)}", None if not agree else all(agree), "GPU solutions within 1e-6 of the CPU ones")
    crit = {c: any(v <= CRITERION for _, v in pb[c]["criterion"]) for c in done}
    smooth = [c for c in ("C2_cube_spherical_cavity", "C4_hollow_sphere_pressure") if c in done]
    verdict("LSP6_smooth_pass", sum(crit[c] for c in smooth), None if len(smooth) < 2 else all(crit[c] for c in smooth),
            "C2 and C4 reach d(n/2, n) <= 1e-4 within the ladder")
    verdict("LSP7_bolt_fails", crit.get("C6_L_bracket_bolt"), None if "C6_L_bracket_bolt" not in done else not crit["C6_L_bracket_bolt"],
            "C6 (clamped bolt hole, graded singular edges) does not reach 1e-4 within the ladder")
    pts = [(n, s) for c in done for n, s in zip(pb[c]["n_dof"], pb[c]["cpu_s"]) if n >= 1e5]
    a = float(np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0]) if len({p[0] for p in pts}) >= 2 else None
    verdict("LSP8_time_exponent", a, None if a is None else a <= 1.3,
            "least-squares exponent of CPU Newton time against unknowns (levels >= 100,000 unknowns, pooled)")
    kb = {c: 1e6 * pb[c]["peak_rss_GB"][-1] / pb[c]["n_dof"][-1] for c in done}
    verdict("LSP9_memory", max(kb.values()) if kb else None, None if len(done) < 6 else max(kb.values()) <= 30,
            "largest peak memory per unknown (kB) at the finest level of a body")
    out["kB_per_unknown"] = kb
    c4 = {r["level"]: r for r in rows.get("C4_hollow_sphere_pressure", []) if not r["cpu"].get("failed")}
    ratios = [(n, c4[n]["criterion_n2_n"]["value"] / c4[n // 2]["exact_rel_L2"]) for n in sorted(c4)
              if "criterion_n2_n" in c4[n] and n // 2 in c4 and c4[n // 2].get("exact_rel_L2")]
    out["c4_d_over_exact"] = ratios
    verdict("LSP10_d_tracks_exact", ratios, None if not ratios else all(0.5 <= q <= 2.0 for _, q in ratios),
            "C4: d(n/2, n) / exact error of level n/2, for every n where both exist (amendment 1)")
    for a in pre.get("amendments", []):
        H.update(a.get("new_hypothesis", {}))
    for h, v in out["hypotheses"].items():
        p = H[h]["prediction"]
        v["prediction"] = p
        v["prediction_confirmed"] = None if v["verdict"] is None else (v["verdict"] == ("TRUE" if p else "FALSE"))
    json.dump(out, open(os.path.join(HERE, "ls_pilot_score.json"), "w"), indent=1, default=float)
    for h, v in out["hypotheses"].items():
        print(h, v["value"], v["verdict"], "confirmed:", v["prediction_confirmed"])
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["precheck", "pilot", "score"])
    ap.add_argument("idx", nargs="?", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--max_level", type=int, default=64)
    a = ap.parse_args()
    if a.cmd == "precheck":
        precheck(a.device)
    elif a.cmd == "pilot":
        pilot(a.idx, a.device, a.max_level, log=lambda m: print(m, flush=True))
    else:
        score()
