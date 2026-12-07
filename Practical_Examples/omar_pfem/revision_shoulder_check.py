"""Shoulder check (pre-registered in revision_results/shoulder_check_preregistration.json, S1-S5), 7 Dec 2026.

Requested by Professor Rabczuk (reply of 7 Dec 2026): absolute errors or errors normalised by a global stress scale;
convergence of the shoulder stresses; comparisons at identical physical locations with consistent integration.

Protocol (no training, no new FEM solve; existing caches and checkpoints):
  * Common evaluation points. In each sphere (groove bottom and the two shoulders, the centres and radius 2*rho of
    revision_groove_check), a cell-centred Cartesian grid with spacing h = radius / N_PER_RADIUS, kept where the
    point lies in the rubber of the half model (y > 0, R_in(z) < r < R_out). Every point has the same weight h^3.
    The SAME points and the SAME weights are used for every solution, so all comparisons are at identical physical
    locations with an identical quadrature.
  * Each discrete solution is evaluated at these points with its OWN mesh: the containing element is found and the
    isoparametric map is inverted (Newton); grad u comes from that element's shape functions at that local
    coordinate; the Cauchy stress follows from the same Neo-Hookean energy and the same element-mean material
    (E, nu averaged over the element's nodes) as the solver and as the paper's regional measure. A point that lies
    outside a coarse mesh's straight-edged boundary is evaluated at the nearest local coordinate inside the closest
    element (clamped); the number of such points is reported per mesh. The evaluation set is restricted to the
    points found inside every reference mesh (43,400, 950,400 and Q20).
  * Solutions: FEM 6,840 (production), FEM 43,400, FEM 950,400, FEM Q20; for each checkpoint in CHECKPOINTS the
    operator on the production mesh and the operator queried at the 950,400 and Q20 nodes.
  * Measures per sphere, per sample, against each reference (950,400 and Q20):
      rel_full = ||s - s_ref|| / ||s_ref||  (Frobenius norm, L2 over the points; the paper's Eq. 10 at common points)
      hyd_share = share of the squared error in the hydrostatic part (deviatoric + hydrostatic parts are orthogonal)
      rel_dev = ||dev(s - s_ref)|| / ||s_ref||
      rel_vm = von Mises relative L2
      abs_full_rms, abs_vm_rms = RMS errors (units of E)
      glob_full, glob_vm = the RMS errors divided by the body-mean von Mises stress of the reference (global scale,
        volume-weighted over the reference's own Gauss points of the whole body)
    plus the sphere means of von Mises and of the pressure p = -tr(s)/3 of every solution (convergence of values).

    python -m omar_pfem.revision_shoulder_check --run_dir /scratch/gole3157/pfem_run --out_json OUT.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from omar_pfem.revision_b3_eval import load_references, cauchy_all, von_mises, predict, U_ONLY_NAMES
from omar_pfem.train_B3 import build_model, neo_hookean_energy_density_batched
from omar_pfem.train_B1 import install_input_norm_for_checkpoint
from omar_pfem.evaluate_B3_qois_finer import FINE_RESOLUTION_STRESS, FINE_RESOLUTION_DISP_ENERGY_REACTION
from omar_pfem.data.data_generate_B3 import groove_radius_of_curvature, groove_R_in
from omar_pfem.data.data_generate_B3_dataset import GROOVE_DEPTH, GROOVE_HALF_WIDTH
from omar_pfem.data.mesh_convergence_B3 import R_IN0, R_OUT, LZ

CHECKPOINTS = ("PI baseline", "Item 2, local-integration-refinement (seed 1, paper's headline run)",
               "Item 4, DD rel_l2 @ N=200 (break-even baseline)", "Item 4, DD hybrid")
CENTRES = {"bottom": (0.30, 0.0, 0.50), "shoulder_low": (0.50, 0.0, 0.35), "shoulder_high": (0.50, 0.0, 0.65)}
REF_TAGS = {"fine": "FEM 950,400", "q20": "FEM Q20"}
SHORT = {CHECKPOINTS[0]: "PI", CHECKPOINTS[1]: "LR seed1", CHECKPOINTS[2]: "DD200", CHECKPOINTS[3]: "DD hybrid"}


def short(lbl):
    parts = lbl.split(" | ")
    return f"{SHORT.get(parts[0], parts[0])} {parts[1]}" if len(parts) == 2 else lbl
FEM_LABELS = {"coarse": "FEM 6,840", "mid": "FEM 43,400", "fine": "FEM 950,400", "q20": "FEM Q20"}


# ---------------------------------------------------------------- common points
def common_points(radius, n_per_radius):
    h = radius / n_per_radius
    k = (np.arange(-n_per_radius, n_per_radius) + 0.5) * h
    gx, gy, gz = np.meshgrid(k, k, k, indexing="ij")
    off = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
    off = off[np.linalg.norm(off, axis=1) < radius]
    pts, lab = [], []
    for name, c in CENTRES.items():
        p = off + np.asarray(c)[None]
        r = np.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2)
        keep = (p[:, 1] > 0) & (r > groove_R_in(p[:, 2], LZ, R_IN0, GROOVE_DEPTH, GROOVE_HALF_WIDTH)) & (r < R_OUT)
        keep &= (p[:, 2] > 0) & (p[:, 2] < LZ)
        pts.append(p[keep])
        lab += [name] * int(keep.sum())
    return np.concatenate(pts), np.array(lab), h ** 3


# ---------------------------------------------------------------- point location in a mesh
def etype_of(geom):
    from torchfem.elements import Hexa1, Hexa2
    return Hexa1() if geom["elements"].shape[1] == 8 else Hexa2()


def locate(points, geom, k=64, n_newton=30, chunk=1024):
    """Containing element and local coordinate of each point, by Newton inversion of the isoparametric map
    of the k elements with the nearest centroids. Returns elem (P,), xi (P,3), inside (P,) bool."""
    et = etype_of(geom)
    nodes = geom["nodes"].detach().cpu().double()
    elems = geom["elements"].detach().cpu()
    cent = nodes[elems].mean(1).numpy()
    tree = cKDTree(cent)
    k = min(k, len(cent))
    _, cand = tree.query(points, k=k)
    cand = torch.as_tensor(np.asarray(cand).reshape(len(points), k))
    P = torch.as_tensor(points, dtype=torch.float64)
    out_e, out_xi, out_in = [], [], []
    for s in range(0, len(points), chunk):
        c = cand[s:s + chunk]                                       # (p, k)
        p = P[s:s + chunk][:, None, :].expand(-1, k, -1).reshape(-1, 3)
        X = nodes[elems[c.reshape(-1)]]                              # (p*k, n, 3)
        xi = torch.zeros(len(p), 3, dtype=torch.float64)
        for _ in range(n_newton):
            N, dN = et.N(xi), et.B(xi)                               # (m, n), (m, 3, n)
            x = torch.einsum("mn,mnd->md", N, X)
            J = torch.einsum("min,mnd->mdi", dN, X)                  # J[d, i] = dx_d / dxi_i
            step = torch.linalg.solve(J, (x - p)[..., None])[..., 0]
            xi = (xi - step).clamp(-3.0, 3.0)
        res = torch.linalg.norm(torch.einsum("mn,mnd->md", et.N(xi), X) - p, dim=1)
        score = xi.abs().max(1).values
        score = torch.where(res < 1e-9, score, torch.full_like(score, 1e9))
        score = score.reshape(-1, k)
        j = score.argmin(1)
        rows = torch.arange(len(j))
        out_in.append(score[rows, j] <= 1.0 + 1e-9)
        out_e.append(c[rows, j])
        out_xi.append(xi.reshape(-1, k, 3)[rows, j])
    elem, xi, inside = torch.cat(out_e), torch.cat(out_xi), torch.cat(out_in)
    # points outside the mesh: nearest element by centroid, local coordinate clamped into the element
    far = ~inside
    if far.any():
        e0 = cand[far, 0]
        X = nodes[elems[e0]]
        pf = P[far]
        x0 = torch.zeros(len(e0), 3, dtype=torch.float64)
        for _ in range(n_newton):
            N, dN = et.N(x0), et.B(x0)
            x = torch.einsum("mn,mnd->md", N, X)
            J = torch.einsum("min,mnd->mdi", dN, X)
            x0 = (x0 - torch.linalg.solve(J, (x - pf)[..., None])[..., 0]).clamp(-1.0, 1.0)
        elem[far], xi[far] = e0, x0
    return elem, xi, inside


def point_operator(geom, elem, xi, device, dtype):
    """dN/dX at each point (P, n, 3) and the element node indices (P, n)."""
    et = etype_of(geom)
    nodes = geom["nodes"].detach().cpu().double()
    conn = geom["elements"].detach().cpu()[elem]
    X = nodes[conn]
    dN = et.B(xi)                                                   # (P, 3, n)
    J = torch.einsum("pin,pnd->pdi", dN, X)
    dNdX = torch.einsum("pin,pid->pnd", dN, torch.linalg.inv(J))
    return dNdX.to(device=device, dtype=dtype), conn.to(device)


def stress_at_points(u, E_node, nu_node, op, geom):
    """Cauchy stress at the points (P, 3, 3); element-mean material, as the solver and the paper's measure."""
    dNdX, conn = op
    u = u.reshape(-1, 3)
    H = torch.einsum("pnj,pnd->pjd", u[conn], dNdX)
    F = (torch.eye(3, dtype=u.dtype, device=u.device) + H).detach().requires_grad_(True)
    E_p = E_node.reshape(-1)[conn].mean(1)                          # conn = the containing element's nodes
    nu_p = nu_node.reshape(-1)[conn].mean(1)
    mu = E_p / (2 * (1 + nu_p))
    lam = E_p * nu_p / ((1 + nu_p) * (1 - 2 * nu_p))
    psi = neo_hookean_energy_density_batched(F, mu, lam)
    P, = torch.autograd.grad(psi.sum(), F)
    F = F.detach()
    return (P @ F.transpose(-1, -2)) / torch.linalg.det(F)[:, None, None]


# ---------------------------------------------------------------- measures
def measures(s, r, w, glob):
    e = s - r
    tr = torch.diagonal(e, dim1=-2, dim2=-1).sum(-1)
    e_hyd2 = 3.0 * (tr / 3.0) ** 2                                  # ||(tr e / 3) I||^2
    e2 = (e * e).sum((-2, -1))
    r2 = (r * r).sum((-2, -1))
    vm_s, vm_r = von_mises(s), von_mises(r)
    W = w.sum()
    out = {"rel_full": float(torch.sqrt((w * e2).sum() / (w * r2).sum())),
           "rel_dev": float(torch.sqrt((w * (e2 - e_hyd2)).sum() / (w * r2).sum())),
           "hyd_share": float((w * e_hyd2).sum() / (w * e2).sum()),
           "rel_vm": float(torch.sqrt((w * (vm_s - vm_r) ** 2).sum() / (w * vm_r ** 2).sum())),
           "abs_full_rms": float(torch.sqrt((w * e2).sum() / W)),
           "abs_vm_rms": float(torch.sqrt((w * (vm_s - vm_r) ** 2).sum() / W))}
    out["glob_full"] = out["abs_full_rms"] / glob
    out["glob_vm"] = out["abs_vm_rms"] / glob
    return out


def values(s, w):
    p = -torch.diagonal(s, dim1=-2, dim2=-1).sum(-1) / 3.0
    return {"mean_vm": float((w * von_mises(s)).sum() / w.sum()), "mean_p": float((w * p).sum() / w.sum()),
            "rms_norm": float(torch.sqrt((w * (s * s).sum((-2, -1))).sum() / w.sum()))}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--n_samples", type=int, default=10)
    ap.add_argument("--n_per_radius", type=int, default=10)
    ap.add_argument("--fine_res", type=int, nargs=3, default=list(FINE_RESOLUTION_STRESS))
    ap.add_argument("--fine_label", default="950400")
    ap.add_argument("--mid_res", type=int, nargs=3, default=list(FINE_RESOLUTION_DISP_ENERGY_REACTION))
    ap.add_argument("--mid_label", default="43400")
    ap.add_argument("--q20_res", type=int, nargs="*", default=[41, 25, 50])
    ap.add_argument("--test_relax_region_check", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    a.ref_json = f"{a.run_dir}/b3_rabczuk_reeval_v2.json"
    a.q20_json = f"{a.run_dir}/b3_quadratic_reference.json"
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    dtype = torch.float64
    t0 = time.time()
    refs = load_references(a, device, dtype)
    n = min(len(refs[t]["samples"]) for t in refs)
    radius = 2.0 * groove_radius_of_curvature(GROOVE_DEPTH, GROOVE_HALF_WIDTH)
    pts, lab, wpt = common_points(radius, a.n_per_radius)

    loc = {}
    for tag in ("coarse", "mid", "fine", "q20"):
        g = refs[tag]["geom_fine"]
        loc[tag] = locate(pts, g)
        print(f"located {len(pts)} points in {FEM_LABELS[tag]} ({g['n_elements']:,} elements): "
              f"{int(loc[tag][2].sum())} inside", flush=True)
    keep = loc["mid"][2] & loc["fine"][2] & loc["q20"][2]
    out = {"radius": radius, "centres": CENTRES, "h": radius / a.n_per_radius, "point_weight": wpt,
           "n_points_total": int(len(pts)), "n_points_kept": int(keep.sum()),
           "n_points_kept_per_sphere": {k: int(((lab == k) & keep.numpy()).sum()) for k in CENTRES},
           "n_points_outside_mesh_after_restriction": {FEM_LABELS[t]: int((keep & ~loc[t][2]).sum()) for t in loc},
           "n_samples": n}
    print(json.dumps({k: out[k] for k in ("n_points_total", "n_points_kept", "n_points_kept_per_sphere",
                                          "n_points_outside_mesh_after_restriction")}), flush=True)
    kn = keep.numpy()
    pts, lab = pts[kn], lab[kn]
    masks = {k: torch.tensor(lab == k, device=device) for k in CENTRES}
    w = torch.full((len(pts),), wpt, dtype=dtype, device=device)
    ops = {t: point_operator(refs[t]["geom_fine"], loc[t][0][keep], loc[t][1][keep], device, dtype) for t in loc}

    models = {}
    for name in CHECKPOINTS:
        path = os.path.join(a.run_dir, U_ONLY_NAMES[name])
        if os.path.exists(path):
            install_input_norm_for_checkpoint(path)
            ck = torch.load(path, map_location=device, weights_only=False)
            m = build_model(argparse.Namespace(**ck["args"]), device).to(dtype)
            m.load_state_dict(ck["model_state"])
            m.eval()
            models[name] = (path, m)

    rows = []
    for i in range(n):
        sols = {}
        for tag in ("coarse", "mid", "fine", "q20"):
            s = refs[tag]["samples"][i]
            sols[FEM_LABELS[tag]] = stress_at_points(s["u_true_f"], s["E_f_t"], s["nu_f_t"], ops[tag], refs[tag]["geom_fine"])
        for name, (path, m) in models.items():
            install_input_norm_for_checkpoint(path)
            for tag, lbl in (("coarse", "on 6,840"), ("fine", "query 950,400"), ("q20", "query Q20")):
                s, g = refs[tag]["samples"][i], refs[tag]["geom_fine"]
                u = predict(m, g, s["E_f_t"], s["nu_f_t"], s["phi_t"])
                sols[f"{name} | {lbl}"] = stress_at_points(u, s["E_f_t"], s["nu_f_t"], ops[tag], g)
        glob = {}
        for tag in REF_TAGS:
            s = refs[tag]["samples"][i]
            sig, wg = cauchy_all(s["u_true_f"], s["E_f_t"], s["nu_f_t"], refs[tag]["geom_fine"])
            glob[tag] = float((von_mises(sig) * wg).sum() / wg.sum())
            del sig, wg
        row = {"sample": i, "phi": refs["coarse"]["samples"][i]["phi"], "body_mean_vm": glob, "values": {}, "errors": {}}
        for lbl, sg in sols.items():
            row["values"][lbl] = {k: values(sg[mk], w[mk]) for k, mk in masks.items()}
            row["errors"][lbl] = {REF_TAGS[t]: {k: measures(sg[mk], sols[REF_TAGS[t]][mk], w[mk], glob[t])
                                                for k, mk in masks.items()} for t in REF_TAGS}
        rows.append(row)
        v = row["values"]
        print(f"sample {i}: shoulder_low mean vM " + " ".join(f"{FEM_LABELS[t]} {v[FEM_LABELS[t]]['shoulder_low']['mean_vm']:.4g}"
                                                             for t in FEM_LABELS), flush=True)
        out["rows"] = rows
        json.dump(out, open(a.out_json, "w"), indent=1)

    # ---------------- summaries and pre-registered scoring
    def mean_err(lbl, ref, sph, key):
        return float(np.mean([r["errors"][lbl][ref][sph][key] for r in rows]))

    def mean_val(lbl, sph, key):
        return float(np.mean([r["values"][lbl][sph][key] for r in rows]))

    sh = ("shoulder_low", "shoulder_high")
    pi_q = {"FEM 950,400": "PI baseline | query 950,400", "FEM Q20": "PI baseline | query Q20"}
    s1 = all(mean_err("FEM 950,400", "FEM Q20", k, "rel_vm") < 0.10 for k in sh) and all(
        abs(mean_val("FEM 43,400", k, "mean_vm") - mean_val("FEM 950,400", k, "mean_vm")) / mean_val("FEM 950,400", k, "mean_vm") < 0.05
        for k in sh)
    s2 = all(mean_err("FEM 950,400", "FEM Q20", k, "rel_full") > 0.20 and mean_err("FEM 950,400", "FEM Q20", k, "hyd_share") > 0.5
             for k in sh)
    have_pi = all(l in sols for l in pi_q.values())
    s3 = have_pi and all(mean_err(pi_q[ref], ref, k, "hyd_share") > 0.5 for ref in pi_q for k in sh)
    s4 = have_pi and all(0.08 <= mean_err(pi_q[ref], ref, k, "rel_vm") <= 0.22 for ref in pi_q for k in sh)
    s5 = have_pi and all(mean_err(pi_q[ref], ref, "bottom", "glob_vm") < 0.25 for ref in pi_q)
    out["score"] = {"S1": bool(s1), "S2": bool(s2), "S3": bool(s3), "S4": bool(s4), "S5": bool(s5)}
    out["seconds"] = time.time() - t0
    json.dump(out, open(a.out_json, "w"), indent=1)
    print(json.dumps(out["score"]), flush=True)
    print("SC points " + json.dumps(out["n_points_kept_per_sphere"]) + " outside " +
          json.dumps(out["n_points_outside_mesh_after_restriction"]))
    for k in CENTRES:
        print(f"SC values {k}: " + "; ".join(f"{FEM_LABELS[t]} vM {mean_val(FEM_LABELS[t], k, 'mean_vm'):.4g} "
                                             f"p {mean_val(FEM_LABELS[t], k, 'mean_p'):.4g}" for t in FEM_LABELS))
    print("SC body mean vM: " + " ".join(f"{REF_TAGS[t]} {np.mean([r['body_mean_vm'][t] for r in rows]):.4g}" for t in REF_TAGS))
    for ref in REF_TAGS.values():
        for lbl in sols:
            if lbl == ref:
                continue
            msg = " | ".join(f"{k} full {100 * mean_err(lbl, ref, k, 'rel_full'):.3g} dev {100 * mean_err(lbl, ref, k, 'rel_dev'):.3g} "
                             f"hyd {100 * mean_err(lbl, ref, k, 'hyd_share'):.0f}% vm {100 * mean_err(lbl, ref, k, 'rel_vm'):.3g} "
                             f"gvm {100 * mean_err(lbl, ref, k, 'glob_vm'):.3g} gfull {100 * mean_err(lbl, ref, k, 'glob_full'):.3g}"
                             for k in CENTRES)
            print(f"SC vs {ref} :: {short(lbl)} :: {msg}")


if __name__ == "__main__":
    main()
