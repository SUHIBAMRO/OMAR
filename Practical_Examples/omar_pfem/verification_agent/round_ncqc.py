"""Rounds NC and QC (26 Dec 2026), one run, two pre-registrations (nc_preregistration.json, qc_preregistration.json).

NC, Newton-corrected operator with complete costs (Cao, O'Leary-Roseberry, Jha, Oden, Ghattas, JCP 2023 on our
platform). The delivered field is the operator's prediction with the supports imposed, repaired if inverted
(admissible_repair2) and corrected by ONE Newton step d of the reference discretization (round_ce.certify, as in the
post-hoc variant CE-bc), damped to u_p + alpha d with alpha the first of 1, 1/2, 1/4, 1/8 that leaves det F > 0 at
every reference quadrature point (alpha = 0 if none; the check is timed and part of the cost). Its errors in every platform measure (no_qoi, the paper's evaluation) are compared with the
uncorrected prediction and with the coarse FEM levels 2-8 of the same test sample (exact evaluation of round QA),
and its cost (repair + step) with the FEM levels and the reference solve, all three re-timed here in the same
process on the same machine.

QC, goal-oriented certificate (Professor Rabczuk's direction A2; Chakraborty, Wick, Zhuang, Rabczuk,
arXiv:2112.11360 for DWR with networks). For quantities J of the prediction u_p (supports imposed, repaired):
  W     strain energy;  R  reaction resultant, component with the larger |R(u_p)|;  pt  the class's point
  displacement;  vm   mean von Mises stress over the disk of radius 0.05 a around the largest von Mises stress of
  u_p outside the corner-exclusion disks (the region is fixed by u_p, not by the reference).
True error e = J(u_ref) - J(u_p). Estimates:
  full    J(u_p + d) - J(u_p), d the Newton step of NC (no extra cost)
  full*   'full' if the undamped step leaves det F > 0 everywhere, else 'lin' (the main estimate; pre-registered
          after the 6-prediction smoke test, in which the undamped step inverted elements in 3 cases)
  lin     J'(u_p) d by central differences along d (= the dual-weighted residual with the fine adjoint, because the
          tangent is symmetric: J' K^-1 (-r) = -z.r with K^T z = J')
  H4, H8  dual-weighted residual with the adjoint solved on the coarse FEM level 4 / 8: z_H from K_H(u_p|H)^T z_H =
          J'_H, eta = -z_H|h . r_h(u_p) (fine residual, no fine factorization); for W, R and pt (vm: not defined).

    python -m omar_pfem.verification_agent.round_ncqc run [--workers 1] [--limit N]   -> ncqc_runs/ (resumable)
    python -m omar_pfem.verification_agent.round_ncqc score                          -> nc_score.json, qc_score.json
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from omar_pfem.verification_agent import round_ce as CE

HERE = CE.HERE
OUT = os.path.join(HERE, "ncqc_runs")
LEVELS = (2, 3, 4, 6, 8)
ADJ_LEVELS = (4, 8)
RHO_LOC = 0.05                       # radius of the local stress disk, fraction of a
EPS = 1e-2                           # central-difference step along d
ALPHAS = (1.0, 0.5, 0.25, 0.125)     # backtracking of the NC step (no inverted element)
QOIS = ("W", "R", "pt", "vm")
MEASURES = ("rel_L2", "rel_H1", "energy", "reaction", "stress_L2", "local_u", "local_vm", "peak_vm")


def units():
    out = []
    for cls, f, src in CE.sources():
        for key in sorted(np.load(f).keys(), key=lambda k: int(k.split("_")[1])):
            out.append((cls, f, src, int(key.split("_")[1])))
    return out


def _solve_level(prob, lev):
    """Production solve with the platform's step fallback (no_qoi.fem); total seconds incl. failed attempts."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    t0 = time.perf_counter()
    for steps in P.STEPS:
        try:
            uc, _ = GA.solve_skfem_pardiso(prob, lev, nsteps=steps)
            if np.all(np.isfinite(uc)):
                return uc, time.perf_counter() - t0, steps
        except Exception:                                 # noqa: PERF203
            pass
    return None, time.perf_counter() - t0, None


def _level(prob, Z, n):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    mesh = str(Z["mesh"]) if "mesh" in Z else "uniform"
    straight = not any("circle" in h for h in prob.desc.get("domain", {}).get("holes", []))
    return GA.level(prob, n, P.grading_plan(prob) if mesh == "graded" else None, straight=straight and mesh == "graded")


def timing(cls, i):
    """Re-timed FEM levels 2-8 and the reference solve of test sample i (cached per sample)."""
    from omar_pfem.verification_agent import no_data as D
    path = os.path.join(OUT, "_timing", f"{cls}__{i}.json")
    if os.path.exists(path):
        return json.load(open(path))
    import warnings
    warnings.filterwarnings("ignore")
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    prob, lev = CE.stored_level(cls, i, Z)
    r = {"class": cls, "i": i, "host": os.uname().nodename}
    for n in LEVELS:
        lc = _level(prob, Z, n)
        _, s, st = _solve_level(prob, lc)
        r[f"fem{n}_seconds"], r[f"fem{n}_steps"] = s, st
    u, s, st = _solve_level(prob, lev)
    nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
    r["reference_seconds"], r["reference_steps"] = s, st
    r["reference_stored_seconds"] = float(Z["seconds"][i])
    un = u[lev["vmap"]] if u is not None else None
    r["reference_resolve_rel_diff"] = float(D.rel_l2(nodes, elems, un, u_ref)) if un is not None else None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path + ".tmp", "w"), indent=0)
    os.replace(path + ".tmp", path)
    return r


class QoI:
    """The four quantities on the stored (reference) mesh, as functions of nodal displacements."""

    def __init__(self, cls, i, Z, u_p):
        from omar_pfem.verification_agent import no_qoi as Q
        self.Q = Q
        self.sr = Q.StoredRef(cls, "test", i, Z)
        self.prob = self.sr.prob
        self.name = sorted(self.sr.pts)[0]
        R, _, _ = self.sr.reaction(u_p)
        self.c = int(np.argmax(np.abs(R)))
        _, G = self.sr.fields(u_p)
        _, vm = Q.cauchy(self.prob, G)
        vm = np.where(self.sr.keep & np.isfinite(vm), vm, -np.inf)
        x0 = self.sr.X[:, int(np.argmax(vm))]
        self.disk = np.hypot(self.sr.X[0] - x0[0], self.sr.X[1] - x0[1]) < RHO_LOC * self.prob.a
        self.x0 = x0.tolist()

    def __call__(self, u):
        _, G = self.sr.fields(u)
        W = self.Q.energy(self.prob, G, self.sr.dx)
        R, _, _ = self.sr.reaction(u)
        _, vm = self.Q.cauchy(self.prob, G)
        m = self.disk
        return {"W": float(W), "R": float(R[self.c]), "pt": float(self.sr.points(u)[self.name]),
                "vm": float((vm[m] * self.sr.dx[m]).sum() / self.sr.dx[m].sum())}


def min_det(q, u):
    """Smallest det F of the field u at the reference quadrature points."""
    _, G = q.sr.fields(u)
    F = G + np.eye(2)[:, :, None]
    return float((F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]).min())


def coarse_adjoint(prob, Z, lev, u_p, qoi, n):
    """Dual-weighted-residual estimates with the adjoint on coarse level n (W, R, pt)."""
    import pypardiso
    from omar_pfem.verification_agent import kinn as K
    from omar_pfem.verification_agent import robust_load_path as RL
    t0 = time.perf_counter()
    lc = _level(prob, Z, n)
    t_mesh = time.perf_counter() - t0
    b, bH = lev["bv"], lc["bv"]
    U = np.zeros(b.N)
    U[lev["vmap"]] = u_p
    uH = K._probe_vec(b, U, lc["nodes"])
    if not np.all(np.isfinite(uH)):
        return {"failed": "probe fine->coarse"}, t_mesh, time.perf_counter() - t0 - t_mesh
    UH = np.zeros(bH.N)
    UH[lc["vmap"]] = uH
    kin, _, residual, stiffness = RL._forms(prob, bH)
    UfH = bH.interpolate(UH)
    F, J, _ = kin(UfH.grad)
    if (J <= 0).any():
        return {"failed": "coarse J <= 0"}, t_mesh, time.perf_counter() - t0 - t_mesh
    KH = stiffness(UfH, F).tocsr()
    DH = np.asarray(lc["D"]).ravel()
    comp = np.zeros(bH.N, int)
    comp[lc["vmap"][:, 1]] = 1
    g = {"W": residual(UfH, F), "R": np.asarray(KH[DH[comp[DH] == qoi.c]].sum(0)).ravel()}
    px, py, pc = prob.desc["points"][qoi.name]
    j = int(np.argmin(np.hypot(lc["nodes"][:, 0] - px, lc["nodes"][:, 1] - py)))
    g["pt"] = np.zeros(bH.N)
    g["pt"][lc["vmap"][j, 0 if pc == "x" else 1]] = 1.0
    free = np.setdiff1d(np.arange(bH.N), DH)
    KfT = KH[free][:, free].T.tocsr()
    kin_h, _, res_h, _ = RL._forms(prob, b)
    Uf = b.interpolate(U)
    Fh, _, _ = kin_h(Uf.grad)
    r = res_h(Uf, Fh) - lev["fext"]
    r[np.asarray(lev["D"]).ravel()] = 0.0
    out = {}
    for k, gv in g.items():
        z = np.zeros(bH.N)
        z[free] = pypardiso.spsolve(KfT, gv[free])
        zn = K._probe_vec(bH, z, lev["nodes"] if "nodes" in lev else None)
        Zh = np.zeros(b.N)
        Zh[lev["vmap"]] = zn
        Zh[np.asarray(lev["D"]).ravel()] = 0.0
        out[k] = float(-(Zh * r).sum())
    return out, t_mesh, time.perf_counter() - t0 - t_mesh


def unit(cls, f, src, i):
    import warnings
    warnings.filterwarnings("ignore")
    from omar_pfem.verification_agent import no_data as D
    from omar_pfem.verification_agent import no_qoi as Q
    path = os.path.join(OUT, f"{cls}__{src}__{i}.json")
    if os.path.exists(path):
        return json.load(open(path))
    tm = timing(cls, i)
    Z = np.load(os.path.join(HERE, "no_runs", cls, "test.npz"))
    nodes, elems, u_ref = Z[f"nodes_{i}"], Z[f"elements_{i}"], Z[f"u_{i}"]
    prob, lev = CE.stored_level(cls, i, Z)
    if not np.allclose(u_ref[lev["fixed"]], 0.0, atol=1e-14):
        raise SystemExit(f"STOP: {cls} test {i}: the stored reference is not zero on the supports")
    lev["nodes"] = nodes
    pred = np.load(f)[f"pred_{i}"]
    if pred.shape != u_ref.shape:
        raise SystemExit(f"STOP: {f} pred_{i} shape {pred.shape} != reference {u_ref.shape}")
    u_bc = pred.copy()
    u_bc[lev["fixed"]] = 0.0
    c, fields = CE.certify(prob, lev, u_bc, nodes, elems)
    r = {"class": cls, "source": src, "file": os.path.relpath(f, CE.REPO), "i": i, "host": os.uname().nodename,
         "true_rel_L2": D.rel_l2(nodes, elems, pred, u_ref)} | c | {"timing": tm}
    if fields is None:
        json.dump(r, open(path, "w"), indent=0)
        return r
    up, uc = fields
    d = uc - up
    q = QoI(cls, i, Z, up)
    # NC delivered field: u_p + alpha d, alpha the first of 1, 1/2, 1/4, 1/8 with det F > 0 at every reference
    # quadrature point (else alpha = 0, the supports-imposed/repaired prediction); the check is part of the cost
    t0 = time.perf_counter()
    alpha = 0.0
    for a_ in ALPHAS:
        if min_det(q, up + a_ * d) > 0:
            alpha = a_
            break
    u_nc = up + alpha * d
    r["nc_seconds"] = r["certificate_seconds"] + (time.perf_counter() - t0)
    r["alpha"] = alpha
    r["min_det"] = {"raw": min_det(q, pred), "pred_bc": min_det(q, up), "full_step": min_det(q, uc),
                    "corrected": min_det(q, u_nc)}
    # NC: the paper's evaluation (no_qoi) of raw, supports-imposed/repaired and corrected fields
    try:
        rp, lq, U, _ = Q.reference(cls, "test", i, Z)
        ref = Q.RefFields(rp, lq, U)
        ev = lambda u: Q.evaluate_nodal(ref, u)
    except RuntimeError:
        ev = q.sr.evaluate
        r["stored_mesh_path"] = True
    r["raw"], r["pred_bc"], r["corrected"] = ev(pred), ev(up), ev(u_nc)
    if alpha < 1.0:
        r["full_step"] = ev(uc)
    # QC (estimates of J(u_ref) - J(u_p); 'full' uses the undamped step, NaN if it inverts elements)
    Jr, Jp, Jc = q(u_ref), q(up), q(uc)
    Jplus, Jminus = q(up + EPS * d), q(up - EPS * d)
    r["qc"] = {"c": q.c, "point": q.name, "disk_center": q.x0, "disk_points": int(q.disk.sum()),
               "J_ref": Jr, "J_p": Jp, "true": {k: Jr[k] - Jp[k] for k in QOIS},
               "full": {k: Jc[k] - Jp[k] for k in QOIS},
               "lin": {k: (Jplus[k] - Jminus[k]) / (2 * EPS) for k in QOIS}}
    r["qc"]["fullstar"] = r["qc"]["full"] if r["min_det"]["full_step"] > 0 else r["qc"]["lin"]
    for n in ADJ_LEVELS:
        est, t_mesh, t_est = coarse_adjoint(prob, Z, lev, up, q, n)
        r["qc"][f"H{n}"] = est | {"mesh_seconds": t_mesh, "seconds": t_est}
    json.dump(r, open(path + ".tmp", "w"), indent=0, default=float)
    os.replace(path + ".tmp", path)
    return r


def run(workers=1, limit=None, log=print):
    U = units()
    if len(U) != 633:
        raise SystemExit(f"STOP: {len(U)} units, expected 633 (round CE sources)")
    if limit:
        U = U[:limit]
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(unit, *u): u for u in U}
        for fu in as_completed(fut):
            r = fu.result()
            done += 1
            if done % 10 == 0 or done == len(U):
                log(f"{done}/{len(U)} units ({time.time() - t:.0f} s); last {r['class']} {r['source']} {r['i']}")


def load():
    rows = []
    for cls, f, src, i in units():
        p = os.path.join(OUT, f"{cls}__{src}__{i}.json")
        if os.path.exists(p):
            rows.append(json.load(open(p)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.workers, a.limit)
    else:
        from omar_pfem.verification_agent import round_ncqc_score as S
        S.score()


if __name__ == "__main__":
    main(sys.argv[1:])
