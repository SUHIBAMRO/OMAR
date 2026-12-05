"""B3 evaluations for the revision of CAS-D-26-02380 (prepared 5 Dec 2026). No training: every quantity
comes from the existing checkpoints and the existing reference solutions in RUN_DIR (no new FEM solve when
the reference caches are present; a missing cache is rebuilt by the same established functions).

Three items, all in one pass per checkpoint:

  r47  Reviewer 4, comment 7 (accuracy and timing from the same configuration). The operator is evaluated
       on the 6,840-element production mesh, its nodal prediction is transferred to the reference mesh
       with the SAME trilinear transfer and the SAME formulas used for the FEM ladder meshes
       (evaluate_B3_fem_discretization_error.compute_one_resolution_vs_fine): displacement and H1 on the
       reference mesh after transfer, strain energy and reaction moment on the production mesh itself.
       A second variant integrates energy and reaction of the transferred field on the reference mesh.
       References: 43,400 elements (paper's accuracy-matched reference) and 950,400 elements.
       The established fine-node-query numbers (evaluate_u_only_checkpoint_against_fine_reference) are
       recomputed on the same samples for side-by-side comparison. Timing: forward pass at the
       production mesh, at the 43,400- and 950,400-element node sets and at the Q20 node set, batch 1,
       on this GPU, plus the FEM solve at the production mesh on the same GPU.
  maps Reviewer 4, comment 3: Cauchy stress (six components + von Mises) at the Gauss points of the
       first element layer next to the mirror plane y = 0 (theta in [0, pi/(Ntheta-1)]), in a window
       around the groove, for the reference solutions (950,400 linear, Q20), the FEM production
       solution transferred, and the selected checkpoints (fine-node query and production transfer).
       Saved as compressed npz; revision_b3_figures.py draws the maps on common colour scales.
  d2   Crashtral-style element-wise comparison (Part D.2 of the revision plan): element-averaged and
       element-maximum von Mises stress, relative L2 over the elements of the groove region and of the
       whole body, per sample, averaged over samples. Same mesh (operator vs FEM, 6,840 elements) and
       against the 950,400 and Q20 references.

Resumable: each checkpoint's results are written to OUT_DIR/results_<key>.json as soon as it is done.

    python -m omar_pfem.revision_b3_eval --run_dir /scratch/gole3157/pfem_run --out_dir /scratch/gole3157/pfem_run/revision_2026_12
"""
import argparse
import json
import os
import re
import time

import h5py
import numpy as np
import torch

from omar_pfem.train_B3 import build_fixed_geometry, apply_dirichlet_b3, build_model
from omar_pfem.train_B1 import install_input_norm_for_checkpoint, _apply_input_norm
from omar_pfem.data.data_generate_B3_dataset import DEFAULT_RESOLUTION, R_GRADING, solve_one_sample
from omar_pfem.data.mesh_convergence_B3 import _field_interpolator, _theta_t_axes
from omar_pfem.evaluate_B3_qois import (compute_region_sigma_full, compute_energy,
                                        compute_reaction, compute_H1_seminorm_rel)
from omar_pfem.evaluate_B3_qois_finer import (generate_fine_reference, interpolate_node_field_to_finer_mesh,
                                              evaluate_u_only_checkpoint_against_fine_reference,
                                              FINE_RESOLUTION_STRESS, FINE_RESOLUTION_DISP_ENERGY_REACTION)
from omar_pfem.evaluate_B3_fem_discretization_error import load_coarse_reference, compute_one_resolution_vs_fine

U_ONLY_NAMES = {   # identical to run_b3_rabczuk_reeval_v2_local.U_ONLY_NAMES (copied to avoid its imports)
    "PI baseline": "b3_training_normalized/checkpoint_50000.pt",
    "Item 2, local-integration-refinement (seed 1, paper's headline run)":
        "b3_training_local_refine/checkpoint_50000.pt",
    "Item 2, local-integration-refinement (seed 2)": "b3_training_local_refine_seed2/checkpoint_50000.pt",
    "Item 2, local-integration-refinement (seed 3)": "b3_training_local_refine_seed3/checkpoint_50000.pt",
    "Items 2/3, attempt 1 (equilibrium, w=1.0)": "b3_equilibrium_augmented/checkpoint_50000.pt",
    "Items 2/3, attempt 2 (equilibrium, w=0.12)": "b3_equilibrium_augmented_v2/checkpoint_50000.pt",
    "Item 4, DD rel_l2 @ N=50": "b3_data_driven_rel_l2_N50/model_best.pt",
    "Item 4, DD rel_l2 @ N=200 (break-even baseline)": "b3_data_driven_rel_l2/model_best.pt",
    "Item 4, DD rel_l2 @ N=400": "b3_data_driven_rel_l2_N400/model_best.pt",
    "Item 4, DD sobolev": "b3_data_driven_sobolev/model_best.pt",
    "Item 4, DD hybrid": "b3_data_driven_hybrid/model_best.pt",
}
MAP_CHECKPOINTS = ("PI baseline", "Item 2, local-integration-refinement (seed 1, paper's headline run)",
                   "Item 4, DD rel_l2 @ N=200 (break-even baseline)", "Item 4, DD hybrid")
TIMED_CHECKPOINT = "PI baseline"
MAP_WINDOW = {"r": (0.27, 0.72), "z": (0.25, 0.75)}   # groove bottom at r = 0.30, z = 0.50


def key_of(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:60]


# ---------------------------------------------------------------- geometry helpers
def gauss_positions(geom):
    """Physical Gauss-point coordinates (n_elem, n_gauss, 3) by the element's own shape functions."""
    from torchfem import Solid
    from torchfem.materials import Hyperelastic3D
    from omar_pfem.torchfem_comparison import neo_hookean_psi_3d
    dtype = geom["nodes"].dtype
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        dev = geom["nodes"].device
        mat = Hyperelastic3D(psi=neo_hookean_psi_3d, params=torch.tensor([1.0, 1.0], dtype=dtype, device=dev))
        with torch.device(dev):
            s = Solid(geom["nodes"], geom["elements"], mat)
        N, _, _ = s.eval_shape_functions(s.etype.ipoints)                 # (n_gauss, n_nodes_per_elem)
        N = N.to(device=dev, dtype=dtype)
    finally:
        torch.set_default_dtype(old)
    return torch.einsum("gn,enD->egD", N, geom["nodes"][geom["elements"]])


def cauchy_all(u, E, nu, geom):
    """Cauchy stress at every Gauss point, (n_elem, n_gauss, 3, 3), and the volume weights (n_elem, n_gauss),
    by the same construction as the paper's regional measure (compute_region_sigma_full)."""
    n_gauss = geom["B"].shape[0]
    mask = torch.ones(geom["n_elements"], n_gauss, dtype=torch.bool, device=u.device)
    sig, w = compute_region_sigma_full(u, E, nu, geom, mask)
    return sig[0].reshape(geom["n_elements"], n_gauss, 3, 3), w.reshape(geom["n_elements"], n_gauss)


def von_mises(sig):
    s = sig - torch.diagonal(sig, dim1=-2, dim2=-1).sum(-1)[..., None, None] / 3.0 * torch.eye(3, dtype=sig.dtype, device=sig.device)
    return torch.sqrt(1.5 * (s * s).sum((-2, -1)))


def element_vm(sig, w):
    vm = von_mises(sig)                                   # (n_elem, n_gauss)
    return (vm * w).sum(1) / w.sum(1), vm.max(1).values, w.sum(1)


def rel_l2(p, r, sel, wt=None):
    d, rr = (p - r)[sel], r[sel]
    if wt is not None:
        return float(torch.sqrt((wt[sel] * d * d).sum() / (wt[sel] * rr * rr).sum()))
    return float(torch.sqrt((d * d).sum() / (rr * rr).sum()))


def elementwise_metrics(sig_p, w, ref_vm, region_elems):
    a_p, m_p, vol = element_vm(sig_p, w)
    a_r, m_r = ref_vm
    allel = torch.ones_like(region_elems)
    out = {}
    for lab, sel in (("region", region_elems), ("body", allel)):
        out[f"avg_vm_rel_l2_{lab}"] = rel_l2(a_p, a_r, sel)
        out[f"max_vm_rel_l2_{lab}"] = rel_l2(m_p, m_r, sel)
        out[f"avg_vm_rel_l2_{lab}_volume_weighted"] = rel_l2(a_p, a_r, sel, vol)
    out["n_region_elements"] = int(region_elems.sum())
    return out


def predict(model, geom, E, nu, phi):
    with torch.no_grad():
        fun = torch.stack([E, nu, phi[:, None].expand(-1, geom["n_nodes"])], dim=2)
        u_net = model(geom["nodes"].unsqueeze(0), _apply_input_norm(fun))
        return apply_dirichlet_b3(u_net, geom, phi)


def transfer_structured(u_c, res_c, res_f, device, dtype):
    """Production-mesh nodal field -> structured linear mesh res_f, exactly as for the FEM ladder meshes."""
    v = interpolate_node_field_to_finer_mesh(u_c[0].cpu().numpy(), *res_c, *res_f, R_GRADING, n_components=3)
    return torch.tensor(v, dtype=dtype, device=device).unsqueeze(0)


def transfer_to_nodes(u_c, res_c, geom_t, device, dtype):
    """Production-mesh nodal field -> arbitrary target nodes given by their parametric (theta, t, z)."""
    th, ts, zs = _theta_t_axes(*res_c, R_GRADING)
    f = _field_interpolator(u_c[0].cpu().numpy().reshape(-1, 3), *res_c, th, ts, zs, 3)
    v = f(geom_t["theta_node"].cpu().numpy(), geom_t["t_node"].cpu().numpy(), geom_t["nodes"][:, 2].cpu().numpy())
    return torch.tensor(v, dtype=dtype, device=device).unsqueeze(0)


def interp_material_to_nodes(E_c, res_c, geom_t):
    th, ts, zs = _theta_t_axes(*res_c, R_GRADING)
    f = _field_interpolator(E_c.reshape(-1, 1), *res_c, th, ts, zs, 1)
    return f(geom_t["theta_node"].cpu().numpy(), geom_t["t_node"].cpu().numpy(),
             geom_t["nodes"][:, 2].cpu().numpy()).reshape(-1)


def slab_selection(geom, pos, ntheta):
    """Gauss points of the first element layer at theta = 0 inside MAP_WINDOW, as (r, z) coordinates."""
    x, y, z = pos[..., 0], pos[..., 1], pos[..., 2]
    th = torch.atan2(y, x)
    r = torch.sqrt(x * x + y * y)
    sel = (th >= -1e-12) & (th <= np.pi / (ntheta - 1) + 1e-12)
    sel &= (r >= MAP_WINDOW["r"][0]) & (r <= MAP_WINDOW["r"][1]) & (z >= MAP_WINDOW["z"][0]) & (z <= MAP_WINDOW["z"][1])
    return sel, r[sel].cpu().numpy().astype(np.float32), z[sel].cpu().numpy().astype(np.float32)


def stress_for_map(sig, sel):
    s = sig[sel]                                          # (n, 3, 3)
    comps = torch.stack([s[:, 0, 0], s[:, 1, 1], s[:, 2, 2], s[:, 0, 1], s[:, 0, 2], s[:, 1, 2], von_mises(s)], 1)
    return comps.cpu().numpy().astype(np.float32)


def time_forward(model, geom, E, nu, phi, n_warm, n_rep, device):
    ts = []
    for i in range(n_warm + n_rep):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        predict(model, geom, E, nu, phi)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if i >= n_warm:
            ts.append(time.perf_counter() - t0)
    return {"n_nodes": int(geom["n_nodes"]), "n_warmup": n_warm, "n_repeats": n_rep,
            "mean_ms": 1000 * float(np.mean(ts)), "median_ms": 1000 * float(np.median(ts)),
            "min_ms": 1000 * float(np.min(ts))}


# ---------------------------------------------------------------- references
def load_references(a, device, dtype):
    R = a.run_dir
    hold = f"{R}/b3_dataset_clean_holdout/dataset.h5"
    refs = {"coarse": load_coarse_reference(hold, a.n_samples, device, dtype)}
    req = not a.test_relax_region_check
    for tag, res, cache in (("mid", tuple(a.mid_res), f".fine_{a.mid_label}.cache.pt"),
                            ("fine", tuple(a.fine_res), f".fine_{a.fine_label}.cache.pt")):
        path = a.ref_json + cache
        print(f"[{tag}] {res}: cache {'FOUND' if os.path.exists(path) else 'MISSING (will solve)'} at {path}", flush=True)
        refs[tag] = generate_fine_reference(hold, res, a.n_samples, device, dtype, cache_path=path,
                                            require_region_mask=req)
    if a.q20_res:
        from omar_pfem.evaluate_B3_qois_quadratic import generate_fine_reference_quadratic
        qr = tuple(a.q20_res)
        path = a.q20_json + f".fine_q20_{qr[0]}_{qr[1]}_{qr[2]}.cache.pt"
        print(f"[q20] {qr}: cache {'FOUND' if os.path.exists(path) else 'MISSING (will solve)'} at {path}", flush=True)
        refs["q20"] = generate_fine_reference_quadratic(hold, qr, a.n_samples, device, dtype, cache_path=path)
    return refs


def fem_tables(refs, device, dtype):
    out = {}
    for lab, (c, f) in {"fem6840_vs_mid": ("coarse", "mid"), "fem6840_vs_fine": ("coarse", "fine"),
                        "mid_vs_fine": ("mid", "fine")}.items():
        out[lab] = compute_one_resolution_vs_fine(refs[c], refs[f], device, dtype, tag=lab)["summary"]
    return out


def precompute_reference_stress(refs, device, dtype, map_samples):
    """Per sample: Gauss-point stress, weights, element von Mises of each reference; region element masks."""
    pre = {}
    for tag in [t for t in ("coarse", "fine", "q20") if t in refs]:
        ref = refs[tag]
        geom = ref["geom_fine"]
        pos = gauss_positions(geom)
        reg = ref["region_mask_fine_torch"]
        ntheta = ref["fine_resolution"][0]
        sel, r, z = slab_selection(geom, pos, ntheta)
        del pos
        pre[tag] = {"pos_sel": sel, "r": r, "z": z, "region_elems": reg.any(1), "vm": [], "map": {}, "w": None}
        for i, s in enumerate(ref["samples"]):
            sig, w = cauchy_all(s["u_true_f"], s["E_f_t"], s["nu_f_t"], geom)
            a_r, m_r, _ = element_vm(sig, w)
            pre[tag]["vm"].append((a_r, m_r))
            if i in map_samples:
                pre[tag]["map"][i] = stress_for_map(sig, sel)
            pre[tag]["w"] = w
            del sig
        print(f"  reference stress ready: {tag} ({geom['n_elements']:,} elements, "
              f"{int(reg.any(1).sum())} region elements, {int(sel.sum())} map points)", flush=True)
    return pre


# ---------------------------------------------------------------- one checkpoint
def evaluate_checkpoint(name, ckpt_path, refs, pre, a, device, dtype, maps_out):
    install_input_norm_for_checkpoint(ckpt_path)
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(argparse.Namespace(**ck["args"]), device).to(dtype)
    model.load_state_dict(ck["model_state"])
    model.eval()
    res = {"checkpoint": ckpt_path, "iter": ck.get("iter") or ck.get("step")}

    coarse = refs["coarse"]
    geom_c = coarse["geom_fine"]
    res_c = tuple(coarse["fine_resolution"])
    op_ref = {"geom_fine": geom_c, "region_mask_fine_torch": coarse["region_mask_fine_torch"],
              "fine_resolution": list(res_c), "coarse_resolution": list(res_c),
              "n_region_fine": coarse["n_region_fine"], "samples": []}
    for s in coarse["samples"]:
        u = predict(model, geom_c, s["E_f_t"], s["nu_f_t"], s["phi_t"])
        op_ref["samples"].append({**s, "u_true_f": u})

    # r47 (a): the FEM-ladder convention, operator on the production mesh
    res["r47_production_mesh"] = {
        tag: compute_one_resolution_vs_fine(op_ref, refs[tag], device, dtype, tag=f"operator@6840 vs {tag}")["summary"]
        for tag in ("mid", "fine")}
    # r47 (b): energy and reaction of the transferred field integrated on the reference mesh
    for tag in ("mid", "fine"):
        f = refs[tag]
        rows = []
        for so, sf in zip(op_ref["samples"], f["samples"]):
            ut = transfer_structured(so["u_true_f"], res_c, tuple(f["fine_resolution"]), device, dtype)
            e_t = compute_energy(ut, sf["E_f_t"], sf["nu_f_t"], f["geom_fine"])
            e_r = compute_energy(sf["u_true_f"], sf["E_f_t"], sf["nu_f_t"], f["geom_fine"])
            _, m_t, _ = compute_reaction(ut, sf["E_f_t"], sf["nu_f_t"], f["geom_fine"])
            _, m_r, _ = compute_reaction(sf["u_true_f"], sf["E_f_t"], sf["nu_f_t"], f["geom_fine"])
            rows.append((float(abs(e_t - e_r) / abs(e_r)), float(abs(m_t - m_r) / abs(m_r))))
        res["r47_production_mesh"][tag]["mean_energy_rel_transferred_integrated_on_reference"] = float(np.mean([r[0] for r in rows]))
        res["r47_production_mesh"][tag]["mean_reaction_moment_y_rel_transferred_integrated_on_reference"] = float(np.mean([r[1] for r in rows]))
    # r47 (c): the established fine-node query, same samples
    res["r47_fine_node_query"] = {
        tag: evaluate_u_only_checkpoint_against_fine_reference(ckpt_path, refs[tag], device, dtype, verbose=False)["summary"]
        for tag in ("mid", "fine")}

    # d2 and maps
    d2 = {"same_mesh_6840_vs_fem": [], "vs_fine_query": [], "vs_fine_transfer": []}
    if "q20" in refs:
        d2.update({"vs_q20_query": [], "vs_q20_transfer": []})
    want_maps = name in MAP_CHECKPOINTS
    for i, so in enumerate(op_ref["samples"]):
        sc = coarse["samples"][i]
        sig_p, w = cauchy_all(so["u_true_f"], sc["E_f_t"], sc["nu_f_t"], geom_c)
        d2["same_mesh_6840_vs_fem"].append(elementwise_metrics(sig_p, w, pre["coarse"]["vm"][i], pre["coarse"]["region_elems"]))
        if want_maps and i in a.map_samples:
            maps_out[f"{key_of(name)}__production__s{i}"] = stress_for_map(sig_p, pre["coarse"]["pos_sel"])
        for tag in [t for t in ("fine", "q20") if t in refs]:
            f = refs[tag]
            sf = f["samples"][i]
            gf = f["geom_fine"]
            u_q = predict(model, gf, sf["E_f_t"], sf["nu_f_t"], sf["phi_t"])
            if tag == "fine":
                u_t = transfer_structured(so["u_true_f"], res_c, tuple(f["fine_resolution"]), device, dtype)
            else:
                u_t = transfer_to_nodes(so["u_true_f"], res_c, gf, device, dtype)
            for var, u in (("query", u_q), ("transfer", u_t)):
                sig, _ = cauchy_all(u, sf["E_f_t"], sf["nu_f_t"], gf)
                d2[f"vs_{tag}_{var}"].append(elementwise_metrics(sig, pre[tag]["w"], pre[tag]["vm"][i], pre[tag]["region_elems"]))
                if want_maps and i in a.map_samples:
                    maps_out[f"{key_of(name)}__{tag}_{var}__s{i}"] = stress_for_map(sig, pre[tag]["pos_sel"])
                del sig
            del u_q, u_t
    res["d2"] = {k: {m: float(np.mean([row[m] for row in v])) for m in v[0]} | {"per_sample": v}
                 for k, v in d2.items()}

    if name == TIMED_CHECKPOINT:
        s0 = coarse["samples"][0]
        tm = {"production_6840": time_forward(model, geom_c, s0["E_f_t"], s0["nu_f_t"], s0["phi_t"], 20, 200, device)}
        for tag, nrep in (("mid", 100), ("fine", 20), ("q20", 50)):
            if tag in refs:
                sf = refs[tag]["samples"][0]
                tm[f"query_{tag}"] = time_forward(model, refs[tag]["geom_fine"], sf["E_f_t"], sf["nu_f_t"], sf["phi_t"], 3, nrep, device)
        t0 = time.perf_counter()
        transfer_structured(op_ref["samples"][0]["u_true_f"], res_c, tuple(refs["fine"]["fine_resolution"]), device, dtype)
        tm["transfer_to_fine_cpu_ms"] = 1000 * (time.perf_counter() - t0)
        res["timing"] = tm
        print(f"  timing: {json.dumps({k: (v['median_ms'] if isinstance(v, dict) else v) for k, v in tm.items()})}", flush=True)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def fem_timing(a, device, dtype, n=3):
    with h5py.File(f"{a.run_dir}/b3_dataset_clean_holdout/dataset.h5", "r") as h5:
        E, nu, phi, u = h5["E_node"][:n], h5["nu_node"][:n], h5["phi"][:n], h5["displacements"][:n]
        el = h5["elapsed_s"][:n]
    rows = []
    for i in range(n):
        r = solve_one_sample(*DEFAULT_RESOLUTION, E[i].astype(np.float64), nu[i].astype(np.float64), float(phi[i]),
                             device=device, dtype=dtype)
        diff = float(np.linalg.norm(r["u"] - u[i]) / np.linalg.norm(u[i]))
        rows.append({"elapsed_s_this_gpu": float(r["elapsed_s"]), "elapsed_s_dataset": float(el[i]),
                     "rel_diff_vs_dataset_solution": diff})
        print(f"  FEM 6,840 sample {i}: {r['elapsed_s']:.2f} s on this device (dataset {el[i]:.2f} s), "
              f"rel diff vs stored solution {diff:.1e}", flush=True)
    return {"rows": rows, "mean_elapsed_s_this_gpu": float(np.mean([r["elapsed_s_this_gpu"] for r in rows]))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ref_json", default=None, help="prefix of the 950,400/43,400 caches (default RUN_DIR/b3_rabczuk_reeval_v2.json)")
    p.add_argument("--q20_json", default=None, help="prefix of the Q20 cache (default RUN_DIR/b3_quadratic_reference.json)")
    p.add_argument("--n_samples", type=int, default=10)
    p.add_argument("--mid_res", type=int, nargs=3, default=list(FINE_RESOLUTION_DISP_ENERGY_REACTION))
    p.add_argument("--fine_res", type=int, nargs=3, default=list(FINE_RESOLUTION_STRESS))
    p.add_argument("--mid_label", default="43400")
    p.add_argument("--fine_label", default="950400")
    p.add_argument("--q20_res", type=int, nargs="*", default=[41, 25, 50])
    p.add_argument("--map_samples", type=int, nargs="*", default=None, help="default: smallest, median, largest phi")
    p.add_argument("--only", nargs="*", default=None, help="subset of checkpoint names (testing)")
    p.add_argument("--checkpoint_root", default=None, help="checkpoints relative to this folder (default RUN_DIR)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--test_relax_region_check", action="store_true", help="local tests on small meshes only")
    a = p.parse_args()
    a.ref_json = a.ref_json or f"{a.run_dir}/b3_rabczuk_reeval_v2.json"
    a.q20_json = a.q20_json or f"{a.run_dir}/b3_quadratic_reference.json"
    if a.q20_res is not None and len(a.q20_res) == 0:
        a.q20_res = None
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    dtype = torch.float64
    t_start = time.time()
    print(f"device {device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""), flush=True)

    refs = load_references(a, device, dtype)
    n = min(len(refs[t]["samples"]) for t in refs)
    for t in refs:
        refs[t]["samples"] = refs[t]["samples"][:n]
    phis = [s["phi"] for s in refs["coarse"]["samples"]]
    if a.map_samples is None:
        order = np.argsort(phis)
        a.map_samples = sorted({int(order[0]), int(order[len(order) // 2]), int(order[-1])})
    print(f"{n} samples; map samples {a.map_samples} (phi {[round(phis[i], 4) for i in a.map_samples]})", flush=True)

    common_path = os.path.join(a.out_dir, "common.json")
    if not os.path.exists(common_path):
        common = {"n_samples": n, "phi": phis, "map_samples": a.map_samples,
                  "resolutions": {t: refs[t]["fine_resolution"] for t in refs},
                  "n_elements": {t: int(refs[t]["geom_fine"]["n_elements"]) for t in refs},
                  "n_nodes": {t: int(refs[t]["geom_fine"]["n_nodes"]) for t in refs},
                  "fem_tables": fem_tables(refs, device, dtype),
                  "fem_timing_6840": fem_timing(a, device, dtype),
                  "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                  "torch": torch.__version__}
        json.dump(common, open(common_path, "w"), indent=1)
    pre = precompute_reference_stress(refs, device, dtype, a.map_samples)

    maps_path = os.path.join(a.out_dir, "maps.npz")
    maps_out = dict(np.load(maps_path)) if os.path.exists(maps_path) else {}
    for tag in pre:
        maps_out[f"coords__{tag}__r"], maps_out[f"coords__{tag}__z"] = pre[tag]["r"], pre[tag]["z"]
        for i in a.map_samples:
            maps_out[f"reference__{tag}__s{i}"] = pre[tag]["map"][i]
    for i in a.map_samples:          # FEM production solution transferred to the references
        u_c = refs["coarse"]["samples"][i]["u_true_f"]
        for tag in [t for t in ("fine", "q20") if t in refs]:
            f = refs[tag]
            u_t = (transfer_structured(u_c, tuple(refs["coarse"]["fine_resolution"]), tuple(f["fine_resolution"]), device, dtype)
                   if tag == "fine" else transfer_to_nodes(u_c, tuple(refs["coarse"]["fine_resolution"]), f["geom_fine"], device, dtype))
            sig, _ = cauchy_all(u_t, f["samples"][i]["E_f_t"], f["samples"][i]["nu_f_t"], f["geom_fine"])
            maps_out[f"fem6840__{tag}_transfer__s{i}"] = stress_for_map(sig, pre[tag]["pos_sel"])
    np.savez_compressed(maps_path, **maps_out)

    root = a.checkpoint_root or a.run_dir
    for name, rel in U_ONLY_NAMES.items():
        if a.only and name not in a.only:
            continue
        out = os.path.join(a.out_dir, f"results_{key_of(name)}.json")
        if os.path.exists(out):
            print(f"[done before] {name}", flush=True)
            continue
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            print(f"[SKIPPED, checkpoint not found] {name}: {path}", flush=True)
            continue
        t0 = time.time()
        print(f"=== {name}", flush=True)
        r = evaluate_checkpoint(name, path, refs, pre, a, device, dtype, maps_out)
        r["name"], r["seconds"] = name, time.time() - t0
        json.dump(r, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)
        np.savez_compressed(maps_path, **maps_out)
        s = r["r47_production_mesh"]
        print(f"  done in {r['seconds']:.0f} s; production mesh vs mid: disp {s['mid']['mean_disp_rel_l2_vs_950400']:.4f} "
              f"energy {s['mid']['mean_energy_rel_vs_950400']:.4f} moment {s['mid']['mean_reaction_moment_y_rel_vs_950400']:.4f}", flush=True)
    print(f"all done in {time.time() - t_start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
