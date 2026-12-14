"""PINO vs. DDNO vs. finite elements, all quantities of interest, against one fine reference per sample
(revision of CAS-D-26-02380, Professor Rabczuk's reply of 14 Dec 2026, second message: "a table comparing
PINO, DDNO and the fastest available FEM solver (CPU or GPU) across all seven cases ... for all QoIs").

This script covers the six plane cases (B1/B2 x three materials). For every one of the held-out test samples
that the paper's same-mesh QoI table already uses (dataset indices ntrain .. ntrain+ntest-1), it

  1. rebuilds the sample's continuous problem from the dataset itself. The generators
     (data_generate_B1/B2.generate_random_sample_*) draw E, nu and the load on the N x N node grid and then
     use the bilinear RegularGridInterpolator of those grid values as the material/load field; the dataset
     stores exactly those grid values (E_node, nu_node, top traction for B1; for B2 the consistent nodal
     inner forces, from which the nodal pressures are recovered by a least-squares solve with the same
     assembly routine). So the same interpolators can be rebuilt without the generator seed;
  2. solves that problem with finite elements on the N=21 training mesh (FEM column) and on a nested fine
     mesh (default N=201, 10x refinement per direction) that serves as the reference;
  3. queries the physics-informed (PI) and the data-driven (DD) checkpoints on the N=21 mesh, with the
     same inputs the training used;
  4. scores FEM(N=21), PI and DD against that ONE fine reference with the project's existing cross-mesh
     QoI routines (high_dof_convergence_study.py): L2, H1 semi-norm, tangent energy norm, PK1 stress field
     (relative L2), peak PK1 at the reference's own peak location, region-averaged and 99th-percentile
     Cauchy stress in a fixed region around that location, and the support reaction resultant(s).

Pre-registered sanity checks, written down before any result was seen (see the job's PREREGISTRATION.md):
  S1  FEM(N=21) on the rebuilt fields reproduces the stored dataset displacement to <= 1e-4 (relative
      L2) for every sample. Otherwise the reconstruction is wrong and the case is flagged.
  S2  The PI checkpoint's same-mesh errors (against the stored N=21 solution, the paper's existing
      definition) reproduce the paper's point5 values when --point5_json is given; |rel. diff.| <= 1e-3
      on the mean H1 semi-norm error. Otherwise the wrong checkpoint/dataset was copied.
  S3  The fine reference converges: on the first --n_check samples a second reference at --check_N is
      solved; its H1 error against the fine reference is reported next to FEM(N=21)'s and must be at most
      one third of it.
  S4  Every Newton solve's relative residual is < 1e-6 (checked independently of the solver).

Usage (one case):
  python -m omar_pfem.revision_pi_dd_fem_qoi --geometry B1 --material neo_hookean \
      --data_path data/B1_neo_hookean.npz --pi_ckpt ckpt/PI_B1_neo_hookean.pt \
      --dd_ckpt adam=dd/B1_neo_hookean_adam/model_best.pt --dd_ckpt adamw=dd/.../model_best.pt \
      --out_json out/qoi_B1_neo_hookean.json
"""
import argparse
import hashlib
import json
import os
import platform
import time

import numpy as np
import torch
from scipy.interpolate import RegularGridInterpolator

from omar_pfem.assembled_direct_solver import solve_assembled_direct
from omar_pfem.gpu_fem_solver import precompute_element_params_B1, precompute_element_params_B2
from omar_pfem.high_dof_convergence_study import (
    _material_query_pts, assemble_traction_top_generic, compute_l2_h1_errors,
    compute_peak_stress_error, compute_reaction_resultant_error, compute_region_cauchy_stress_error,
    compute_tangent_energy_error, find_fine_peak_stress, select_fixed_region)
from omar_pfem.no_ground_truth_fast import check_convergence
from omar_pfem.physical_quantities_eval import (as_solved_field, build_model, gauss_quantities,
                                                reaction_errors, stress_errors)

LX = LY = 1.0
R_IN, R_OUT, TH_MAX = 1.0, 2.0, np.pi / 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------------
# 1. Rebuild the continuous problem of one dataset sample
# ----------------------------------------------------------------------------------------------------
def _grid_index(vals, grid, what):
    step = grid[1] - grid[0]
    idx = np.rint((vals - grid[0]) / step).astype(int)
    err = float(np.max(np.abs(grid[idx] - vals)))
    assert err < 1e-5, f"{what}: dataset nodes are not on the expected grid (max offset {err:.2e})"
    return idx


def rebuild_fields(sample, geometry, N):
    """Returns ({'E','nu','ty'|'p'} interpolators, info). Same construction as the generators."""
    xy = np.asarray(sample["xy"], dtype=np.float64)
    if geometry == "B1":
        g = np.linspace(0.0, LX, N)
        gy = np.linspace(0.0, LY, N)
        ix, iy = _grid_index(xy[:, 0], g, "x"), _grid_index(xy[:, 1], gy, "y")
        assert len(set(zip(ix.tolist(), iy.tolist()))) == N * N
        E = np.zeros((N, N)); nu = np.zeros((N, N)); ty = np.zeros((N, N))
        E[ix, iy] = sample["E_node"]; nu[ix, iy] = sample["nu_node"]
        f = np.asarray(sample["node_forces"], dtype=np.float64)
        top = np.where(np.abs(xy[:, 1] - LY) < 1e-6)[0]
        assert np.all(f[:, 0] == 0.0), "B1: x-component of the top load is expected to be zero"
        off_top = np.setdiff1d(np.arange(len(xy)), top)
        assert np.all(f[off_top] == 0.0), "B1: load expected on the top edge only"
        ty[ix[top], iy[top]] = f[top, 1]
        mk = lambda a: RegularGridInterpolator((g, gy), a, method="linear", bounds_error=False,
                                               fill_value=None)
        return {"E": mk(E), "nu": mk(nu), "ty": mk(ty)}, {"load": "top traction values (stored)"}

    from omar_pfem.data.data_generate_B2 import assemble_traction_inner_curved
    th = np.linspace(0.0, TH_MAX, N)
    r = np.linspace(R_IN, R_OUT, N)
    theta = np.arctan2(xy[:, 1], xy[:, 0]); rad = np.linalg.norm(xy, axis=1)
    it, ir = _grid_index(theta, th, "theta"), _grid_index(rad, r, "r")
    assert len(set(zip(it.tolist(), ir.tolist()))) == N * N
    E = np.zeros((N, N)); nu = np.zeros((N, N))
    E[it, ir] = sample["E_node"]; nu[it, ir] = sample["nu_node"]
    mk = lambda a: RegularGridInterpolator((th, r), a, method="linear", bounds_error=False,
                                           fill_value=None)
    # nodal inner pressures from the stored consistent forces: F = A p, A assembled column by column.
    # The dataset stores float32 coordinates; the generator assembled on its float64 grid, so rebuild it.
    from omar_pfem.data.data_generate_B2 import generate_grid_Q4_ring
    nodes, elements = generate_grid_Q4_ring(R_IN, R_OUT, N, N)
    assert np.allclose(nodes, xy, atol=1e-5) and np.array_equal(elements, np.asarray(sample["quad"])), \
        "B2: dataset mesh differs from generate_grid_Q4_ring(1, 2, N, N)"
    rad = np.linalg.norm(nodes, axis=1)
    inner = np.where(np.abs(rad - R_IN) < 1e-6)[0]
    A = np.zeros((2 * len(inner), N))
    for k in range(N):
        P = np.zeros((N, N)); P[k, 0] = 1.0
        F = assemble_traction_inner_curved(nodes, elements, R_IN, mk(P)).reshape(-1, 2)
        A[:, k] = F[inner].reshape(-1)
    b = np.asarray(sample["node_forces"], dtype=np.float64)[inner].reshape(-1)
    p_vals, *_ = np.linalg.lstsq(A, b, rcond=None)
    resid = float(np.linalg.norm(A @ p_vals - b) / (np.linalg.norm(b) + 1e-30))
    assert resid < 1e-5, f"B2: stored inner forces are not a consistent pressure load (resid {resid:.2e})"
    Pg = np.zeros((N, N)); Pg[:, 0] = p_vals
    return ({"E": mk(E), "nu": mk(nu), "p": mk(Pg)},
            {"load": "inner pressure recovered from consistent nodal forces",
             "pressure_recovery_rel_residual": resid})


# ----------------------------------------------------------------------------------------------------
# 2. Finite-element solve of the rebuilt problem on an N x N mesh
# ----------------------------------------------------------------------------------------------------
def fem_problem(geometry, N, fields, material):
    if geometry == "B1":
        from omar_pfem.data.data_generate_B1 import generate_grid_Q4
        nodes, elements = generate_grid_Q4(LX, LY, N, N)
        bottom = np.where(np.abs(nodes[:, 1]) < 1e-12)[0]
        fixed = np.concatenate([2 * bottom, 2 * bottom + 1])
        fext = assemble_traction_top_generic(nodes, elements, LY, fields["ty"], "Q4")
        params = precompute_element_params_B1(nodes, elements, fields["E"], fields["nu"], material)
    else:
        from omar_pfem.data.data_generate_B2 import assemble_traction_inner_curved, generate_grid_Q4_ring
        nodes, elements = generate_grid_Q4_ring(R_IN, R_OUT, N, N)
        th0 = np.where(np.abs(nodes[:, 1]) < 1e-9)[0]
        th90 = np.where(np.abs(nodes[:, 0]) < 1e-9)[0]
        fixed = np.concatenate([2 * th0 + 1, 2 * th90])
        fext = assemble_traction_inner_curved(nodes, elements, R_IN, fields["p"])
        params = precompute_element_params_B2(nodes, elements, fields["E"], fields["nu"], material)
    free = np.setdiff1d(np.arange(2 * len(nodes)), fixed)
    return nodes, elements, free, fext, params


def fem_solve(geometry, N, fields, material, device, nsteps=10):
    nodes, elements, free, fext, params = fem_problem(geometry, N, fields, material)
    prev = torch.get_default_dtype()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    try:
        u0 = None
        for step in range(1, nsteps + 1):
            u = solve_assembled_direct(nodes, elements, free, (step / nsteps) * fext, *params,
                                       dtype=torch.float64, material=material, order="Q4",
                                       device=device, u0_init=u0)
            u0 = (u.reshape(-1) if torch.is_tensor(u) else np.asarray(u).reshape(-1))
        if device.type == "cuda":
            torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        u_np = (u0.detach().cpu().numpy() if torch.is_tensor(u0) else np.asarray(u0)).astype(np.float64)
        chk = check_convergence(nodes, elements, free, fext, params, u_np, material, "Q4", device,
                                torch.float64)
    finally:
        torch.set_default_dtype(prev)
    return {"nodes": nodes, "elements": elements, "u": u_np.reshape(-1, 2), "N": N}, wall, \
        float(chk["relative_residual"])


# ----------------------------------------------------------------------------------------------------
# 3. Operator prediction on the N=21 mesh (same call as physical_quantities_eval.py)
# ----------------------------------------------------------------------------------------------------
def operator_predict(model, geometry, sample, material, args, device):
    if geometry == "B1":
        from omar_pfem.train_B1 import total_potential_energy_Q4_hyperelastic as energy_pred
        bnd = (torch.tensor(sample["top_edges"], device=device, dtype=torch.long),
               torch.tensor(sample["bottom_nodes"], device=device, dtype=torch.long))
        geo_kw = {"Ly": LY}
    else:
        from omar_pfem.train_B2 import total_potential_energy_Q4_hyperelastic as energy_pred
        bnd = (torch.tensor(sample["inner_edges"], device=device, dtype=torch.long),
               torch.tensor(sample["theta0_nodes"], device=device, dtype=torch.long),
               torch.tensor(sample["thetahalfpi_nodes"], device=device, dtype=torch.long))
        geo_kw = {"R_out": R_OUT}
    xy = torch.tensor(sample["xy"], device=device, dtype=torch.float32)
    quad = torch.tensor(sample["quad"], device=device, dtype=torch.long)
    E_b = torch.tensor(sample["E_node"][None], device=device, dtype=torch.float32)
    nu_b = torch.tensor(sample["nu_node"][None], device=device, dtype=torch.float32)
    f_b = torch.tensor(sample["node_forces"][None], device=device, dtype=torch.float32)
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        with torch.no_grad():
            _, _, _, uv, _ = energy_pred(xy, quad, *bnd, model, E_b, nu_b, f_b,
                                         use_soft_dirichlet=bool(args.use_soft_dirichlet),
                                         mode="plane_strain", dtype=torch.float32,
                                         fun_dim=args.fun_dim, material=material, **geo_kw)
    finally:
        torch.set_default_dtype(prev)
    return uv[0].double().cpu().numpy()


def load_model(path, args, device):
    model = build_model(args, device).to(torch.float32)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model


# ----------------------------------------------------------------------------------------------------
# 4. Scoring
# ----------------------------------------------------------------------------------------------------
def b2_reaction_resultants(field, fields, material, device):
    """B2: the constrained component summed over each symmetry edge (u_y on theta=0, u_x on theta=pi/2),
    the same components physical_quantities_eval.py uses for B2, assembled on the field's own mesh."""
    nodes, elements, u = field["nodes"], field["elements"], field["u"]
    q = _material_query_pts(nodes, "B2")
    _, _, R = gauss_quantities(nodes, elements, u, fields["E"](q), fields["nu"](q), material,
                               "plane_strain", "Q4", device, torch.float64)
    R = R.detach().cpu().numpy()
    th0 = np.where(np.abs(nodes[:, 1]) < 1e-9)[0]
    th90 = np.where(np.abs(nodes[:, 0]) < 1e-9)[0]
    return np.array([R[th0, 1].sum(), R[th90, 0].sum()])


def score_vs_fine(coarse, fine, geometry, material, fields, star, device):
    geom_kw = {"Lx": LX, "Ly": LY} if geometry == "B1" else {}
    x_star, peak_ref, region_pts, region_w = star
    out = {}
    l2h1 = compute_l2_h1_errors(coarse, fine, "Q4", geometry, **geom_kw)
    out["L2_rel"] = float(l2h1["l2_rel"]); out["H1_semi_rel"] = float(l2h1["h1_semi_rel"])
    en = compute_tangent_energy_error(coarse, fine, "Q4", "Q4", geometry, material, device,
                                      torch.float64, field_fns=fields, **geom_kw)
    out["energy_rel"] = float(en["tangent_energy_rel"])
    pk = compute_peak_stress_error(coarse, fine, x_star, peak_ref, "Q4", geometry, material,
                                   fields["E"], fields["nu"], device, torch.float64, **geom_kw)
    out["P_field_rel_L2"] = float(pk["stress_field_l2_rel"])
    out["P_peak_rel_err"] = float(pk["peak_stress_rel_err"])
    ca = compute_region_cauchy_stress_error(coarse, fine, region_pts, region_w, "Q4", geometry, material,
                                            fields["E"], fields["nu"], device, torch.float64, **geom_kw)
    out["cauchy_region_avg_rel_err"] = float(ca["region_cauchy_avg_rel_err"])
    out["cauchy_region_p99_rel_err"] = float(ca["region_cauchy_p99_rel_err"])
    if geometry == "B1":
        rr = compute_reaction_resultant_error(coarse, fine, "B1", material, fields["E"], fields["nu"],
                                              device, torch.float64, order="Q4")
        out["reaction_resultant_rel_err"] = float(rr["reaction_resultant_rel_err"])
    else:
        rc = b2_reaction_resultants(coarse, fields, material, device)
        rf = b2_reaction_resultants(fine, fields, material, device)
        for k in range(2):
            out[f"reaction_resultant_rel_err_edge{k}"] = float(abs(rc[k] - rf[k]) / (abs(rf[k]) + 1e-30))
    return out


def score_same_mesh(u_pred, u_ref, sample, geometry, material, device):
    """The paper's existing same-mesh definition (physical_quantities_eval.py), used only for S2 and to
    report PI/DD against the stored N=21 solution as well."""
    from omar_pfem.high_dof_convergence_study import compute_l2_h1_errors_cross_order
    geom_kw = {"Lx": LX, "Ly": LY} if geometry == "B1" else {"R_out": R_OUT}
    nodes_np, elems_np = np.asarray(sample["xy"]), np.asarray(sample["quad"])
    rms = lambda a: np.sqrt(np.mean(a ** 2))
    rec = {"disp_rel_L2": 0.5 * (rms(u_pred[:, 0] - u_ref[:, 0]) / (rms(u_ref[:, 0]) + 1e-12)
                                 + rms(u_pred[:, 1] - u_ref[:, 1]) / (rms(u_ref[:, 1]) + 1e-12))}
    fp, fr = as_solved_field(nodes_np, elems_np, u_pred), as_solved_field(nodes_np, elems_np, u_ref)
    h1 = compute_l2_h1_errors_cross_order(fp, fr, "Q4", "Q4", geometry, **geom_kw)
    rec["L2_rel"] = float(h1["l2_rel"]); rec["H1_semi_rel"] = float(h1["h1_semi_rel"])
    en = compute_tangent_energy_error(fp, fr, "Q4", "Q4", geometry, material, device, torch.float64,
                                      **geom_kw)
    rec["energy_rel"] = float(en["tangent_energy_rel"])
    P_p, w, R_p = gauss_quantities(nodes_np, elems_np, u_pred, sample["E_node"], sample["nu_node"],
                                   material, "plane_strain", "Q4", device, torch.float64)
    P_r, _, R_r = gauss_quantities(nodes_np, elems_np, u_ref, sample["E_node"], sample["nu_node"],
                                   material, "plane_strain", "Q4", device, torch.float64)
    st = stress_errors(P_p, P_r, w)
    rec["P_rel_L2"] = st["P_rel_L2"]; rec["P_peak_rel_err"] = st["P_peak_rel_err"]
    if geometry == "B1":
        cons = [(np.asarray(sample["bottom_nodes"]), [0, 1])]
    else:
        cons = [(np.asarray(sample["theta0_nodes"]), [1]), (np.asarray(sample["thetahalfpi_nodes"]), [0])]
    for k, (idx, comps) in enumerate(cons):
        tag = "" if len(cons) == 1 else f"_edge{k}"
        rec["reaction_resultant_rel_err" + tag] = reaction_errors(R_p, R_r, idx, comps)[
            "reaction_resultant_rel_err"]
    return rec


def summarize(rows):
    keys = rows[0].keys()
    return {k: {"mean": float(np.mean([r[k] for r in rows])), "median": float(np.median([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows])), "max": float(np.max([r[k] for r in rows]))}
            for k in keys}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--geometry", required=True, choices=["B1", "B2"])
    p.add_argument("--material", required=True, )
    p.add_argument("--data_path", required=True)
    p.add_argument("--pi_ckpt", required=True)
    p.add_argument("--dd_ckpt", action="append", default=[], help="label=path, repeatable")
    p.add_argument("--ntrain", type=int, default=800)
    p.add_argument("--ntest", type=int, default=50)
    p.add_argument("--N", type=int, default=21)
    p.add_argument("--fine_N", type=int, default=201)
    p.add_argument("--check_N", type=int, default=101)
    p.add_argument("--n_check", type=int, default=5)
    p.add_argument("--region_radius", type=float, default=0.15)
    p.add_argument("--point5_json", default=None)
    p.add_argument("--out_json", required=True)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--max_samples", type=int, default=None, help="testing only")
    # architecture: identical to every checkpoint of the study
    p.add_argument("--model", default="Transolver_Irregular_Mesh")
    p.add_argument("--n_hidden", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=8)
    p.add_argument("--mlp_ratio", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--unified_pos", type=int, default=0)
    p.add_argument("--ref", type=int, default=16)
    p.add_argument("--slice_num", type=int, default=128)
    p.add_argument("--fun_dim", type=int, default=4)
    p.add_argument("--use_soft_dirichlet", type=int, default=1)
    args = p.parse_args()
    assert (args.fine_N - 1) % (args.N - 1) == 0 and (args.check_N - 1) % (args.N - 1) == 0, \
        "reference meshes must be nested refinements of the N mesh"

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    print(f"device: {gpu}")
    torch.set_default_dtype(torch.float32)

    if args.geometry == "B1":
        from omar_pfem.train_B1 import load_fem_dataset_Q4_with_materials_and_random_force as load_ds
    else:
        from omar_pfem.train_B2 import load_fem_dataset_Q4_with_materials_and_random_force as load_ds
    _, test = load_ds(args.data_path, args.ntrain, args.ntest)
    if args.max_samples:
        test = test[:args.max_samples]
    print(f"{len(test)} held-out samples (dataset indices {args.ntrain}..{args.ntrain + len(test) - 1})")

    models = {"PI": load_model(args.pi_ckpt, args, device)}
    ckpt_info = {"PI": {"path": args.pi_ckpt, "sha256": sha256(args.pi_ckpt)}}
    for spec in args.dd_ckpt:
        lab, path = spec.split("=", 1)
        models[f"DD_{lab}"] = load_model(path, args, device)
        ckpt_info[f"DD_{lab}"] = {"path": path, "sha256": sha256(path)}

    rows = {k: [] for k in ["FEM"] + list(models)}
    same_mesh = {k: [] for k in models}
    per_sample, checks = [], {"S1_fem_vs_stored_rel_L2": [], "S4_max_rel_residual": 0.0, "S3": []}
    t_start = time.time()
    for i, s in enumerate(test):
        fields, info = rebuild_fields(s, args.geometry, args.N)
        coarse, t_c, res_c = fem_solve(args.geometry, args.N, fields, args.material, device)
        assert np.allclose(coarse["nodes"], s["xy"], atol=1e-5) and np.array_equal(coarse["elements"], s["quad"])
        u_st = np.asarray(s["uv_exact"], dtype=np.float64)
        s1 = float(np.linalg.norm(coarse["u"] - u_st) / np.linalg.norm(u_st))
        checks["S1_fem_vs_stored_rel_L2"].append(s1)
        fine, t_f, res_f = fem_solve(args.geometry, args.fine_N, fields, args.material, device)
        checks["S4_max_rel_residual"] = max(checks["S4_max_rel_residual"], res_c, res_f)

        x_star, peak_ref = find_fine_peak_stress(fine, "Q4", args.geometry, args.material, fields["E"],
                                                 fields["nu"], device, torch.float64)
        region_pts, region_w = select_fixed_region(fine, "Q4", x_star, args.region_radius)
        star = (x_star, peak_ref, region_pts, region_w)

        rec = {"dataset_index": args.ntrain + i, "S1": s1, "fem_wall_s_N": t_c, "fem_wall_s_fine": t_f,
               "x_star": x_star[0].tolist(), **{k: v for k, v in info.items() if k != "load"}}
        sc = score_vs_fine(coarse, fine, args.geometry, args.material, fields, star, device)
        rows["FEM"].append(sc); rec["FEM"] = sc
        for name, m in models.items():
            u = operator_predict(m, args.geometry, s, args.material, args, device)
            pred = {"nodes": coarse["nodes"], "elements": coarse["elements"], "u": u, "N": args.N}
            sc = score_vs_fine(pred, fine, args.geometry, args.material, fields, star, device)
            rows[name].append(sc); rec[name] = sc
            sm = score_same_mesh(u, u_st, s, args.geometry, args.material, device)
            same_mesh[name].append(sm); rec[name + "_same_mesh"] = sm

        if i < args.n_check:
            mid, _, res_m = fem_solve(args.geometry, args.check_N, fields, args.material, device)
            h1_mid = compute_l2_h1_errors(mid, fine, "Q4", args.geometry,
                                          **({"Lx": LX, "Ly": LY} if args.geometry == "B1" else {}))
            checks["S3"].append({"dataset_index": args.ntrain + i,
                                 "H1_check_N_vs_fine": float(h1_mid["h1_semi_rel"]),
                                 "H1_FEM_N_vs_fine": rows["FEM"][-1]["H1_semi_rel"]})
            checks["S4_max_rel_residual"] = max(checks["S4_max_rel_residual"], res_m)
        per_sample.append(rec)
        print(f"  [{i + 1}/{len(test)}] S1={s1:.1e}  H1: FEM {rows['FEM'][-1]['H1_semi_rel']:.4f}  "
              + "  ".join(f"{k} {rows[k][-1]['H1_semi_rel']:.4f}" for k in models)
              + f"  (fine solve {t_f:.1f} s, elapsed {time.time() - t_start:.0f} s)", flush=True)

    s1max = float(np.max(checks["S1_fem_vs_stored_rel_L2"]))
    pi_sm = summarize(same_mesh["PI"])
    s2 = None
    if args.point5_json and os.path.exists(args.point5_json):
        ref = json.load(open(args.point5_json))["metrics"]["H1_semi_rel"]["mean"]
        s2 = {"paper_point5_H1_mean": ref, "this_run_H1_mean": pi_sm["H1_semi_rel"]["mean"],
              "rel_diff": abs(pi_sm["H1_semi_rel"]["mean"] - ref) / ref}
    s3_ok = all(c["H1_check_N_vs_fine"] <= c["H1_FEM_N_vs_fine"] / 3 for c in checks["S3"])
    verdict = {"S1_pass": s1max <= 1e-4, "S1_max": s1max,
               "S2": s2, "S2_pass": (s2 is None) or s2["rel_diff"] <= 1e-3,
               "S3_pass": s3_ok, "S4_pass": checks["S4_max_rel_residual"] < 1e-6,
               "S4_max": checks["S4_max_rel_residual"]}
    report = {
        "geometry": args.geometry, "material": args.material, "data_path": args.data_path,
        "data_sha256": sha256(args.data_path), "checkpoints": ckpt_info,
        "N": args.N, "fine_N": args.fine_N, "ntrain_skipped": args.ntrain, "ntest": len(test),
        "device": gpu, "torch": torch.__version__, "host": platform.node(),
        "checks": checks, "verdict": verdict,
        "vs_fine_reference": {k: summarize(v) for k, v in rows.items()},
        "same_mesh_vs_stored_N21": {k: summarize(v) for k, v in same_mesh.items()},
        "per_sample": per_sample, "wall_s": time.time() - t_start,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=1)
    print("\nverdict:", json.dumps(verdict))
    print(f"{'quantity':<30}" + "".join(f"{k:>14}" for k in rows))
    for q in rows["FEM"][0]:
        print(f"{q:<30}" + "".join(f"{report['vs_fine_reference'][k][q]['mean'] * 100:>13.2f}%" for k in rows))
    print(f"written: {args.out_json}")


if __name__ == "__main__":
    main()
