"""Reviewer 4, comment 7: accuracy and cost from ONE configuration, all on one GPU and one reference (8 Dec 2026).

Descriptive recomputation of the submitted Table 30 (no hypothesis, no training). Everything against the 43,400-element
FEM reference of the submitted Section 7.4 (41, 36, 32), on the same 10 held-out samples:

  * operator (PI baseline checkpoint) on the 6,840-element PRODUCTION mesh: nodal prediction transferred to the reference
    mesh with the production mesh's trilinear shape functions (the same transfer as for the FEM meshes below),
    displacement error on the reference mesh; strain energy and reaction moment on the production mesh itself;
  * the same operator queried at the reference nodes (the submitted configuration, for comparison);
  * an FEM ladder of the family used for the submitted matching (600, 3,240, 9,464, 20,808, 38,808 elements,
    (4k+1, 2k, 4k-1) for k = 3, 5, 7, 9, 11; all coarser than the reference) and the production mesh (21, 20, 19),
    every mesh solved NOW on this GPU (fresh caches) so that its solve time is measured on the same device;
  * errors as in the submitted text: displacement = mean over samples of the relative L2 error; energy and reaction
    moment = pooled RMS relative error sqrt(mean (p - t)^2) / sqrt(mean t^2); per-sample means also reported;
  * operator inference time at the production mesh, batch 1, median, on this GPU;
  * accuracy-matched mesh = cheapest ladder mesh whose own error is <= the operator's (production-mesh
    configuration), speed-up = FEM time / operator time, break-even = training cost / per-sample saving
    (training cost 6,980.3 s, submitted text).

    python -m omar_pfem.revision_r47_breakeven --run_dir /scratch/gole3157/pfem_run --out_dir OUT
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from omar_pfem.revision_b3_eval import predict, transfer_structured, time_forward, U_ONLY_NAMES
from omar_pfem.train_B3 import build_model
from omar_pfem.train_B1 import install_input_norm_for_checkpoint
from omar_pfem.evaluate_B3_qois import compute_energy, compute_reaction
from omar_pfem.evaluate_B3_qois_finer import (generate_fine_reference, interpolate_node_field_to_finer_mesh,
                                              FINE_RESOLUTION_DISP_ENERGY_REACTION)
from omar_pfem.evaluate_B3_fem_discretization_error import load_coarse_reference
from omar_pfem.data.data_generate_B3_dataset import R_GRADING

TRAINING_SECONDS = 6980.3
LADDER_K = (3, 5, 7, 9, 11)
PRODUCTION = (21, 20, 19)


def disp_rel(u_c, res_c, ref, device, dtype):
    u_t = transfer_structured(u_c, tuple(res_c), tuple(ref["fine_resolution"]), device, dtype)
    return float(torch.sqrt(torch.mean(torch.sum((u_t - ref["u"]) ** 2, dim=2)))
                 / torch.sqrt(torch.mean(torch.sum(ref["u"] ** 2, dim=2))))


def scalars(u, s, geom):
    e = float(compute_energy(u, s["E_f_t"], s["nu_f_t"], geom)[0])
    _, m, _ = compute_reaction(u, s["E_f_t"], s["nu_f_t"], geom)
    return e, float(m[0])


def summarise(rows):
    out = {"disp_mean": float(np.mean([r["disp"] for r in rows]))}
    for q in ("energy", "moment"):
        p = np.array([r[q] for r in rows]); t = np.array([r[q + "_ref"] for r in rows])
        out[f"{q}_pooled_rms"] = float(np.sqrt(np.mean((p - t) ** 2)) / np.sqrt(np.mean(t ** 2)))
        out[f"{q}_mean"] = float(np.mean(np.abs(p - t) / np.abs(t)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_samples", type=int, default=10)
    ap.add_argument("--ladder_k", type=int, nargs="*", default=list(LADDER_K))
    ap.add_argument("--ref_res", type=int, nargs=3, default=list(FINE_RESOLUTION_DISP_ENERGY_REACTION))
    ap.add_argument("--ref_label", default="43400")
    ap.add_argument("--production", type=int, nargs=3, default=list(PRODUCTION))
    ap.add_argument("--test_relax_region_check", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    dtype = torch.float64
    hold = f"{a.run_dir}/b3_dataset_clean_holdout/dataset.h5"
    out = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "training_seconds": TRAINING_SECONDS}
    print("device", out["device"], flush=True)

    ref_cache = f"{a.run_dir}/b3_rabczuk_reeval_v2.json.fine_{a.ref_label}.cache.pt"
    R = generate_fine_reference(hold, tuple(a.ref_res), a.n_samples, device, dtype, cache_path=ref_cache,
                                require_region_mask=not a.test_relax_region_check)
    C = load_coarse_reference(hold, a.n_samples, device, dtype)
    n = min(len(R["samples"]), len(C["samples"]), a.n_samples)
    R["samples"] = R["samples"][:n]
    refs = []
    for s in R["samples"]:
        e, m = scalars(s["u_true_f"], s, R["geom_fine"])
        refs.append({"u": s["u_true_f"], "fine_resolution": R["fine_resolution"], "energy": e, "moment": m})

    def score(u_list, res, samples, geom, tag):
        rows = []
        for i in range(n):
            e, m = scalars(u_list[i], samples[i], geom)
            rows.append({"disp": disp_rel(u_list[i], res, {**refs[i], "fine_resolution": R["fine_resolution"]}, device, dtype),
                         "energy": e, "energy_ref": refs[i]["energy"], "moment": m, "moment_ref": refs[i]["moment"]})
        s = summarise(rows)
        print(f"R47 {tag}: disp {100 * s['disp_mean']:.3f}%  energy pooled {100 * s['energy_pooled_rms']:.3f}% "
              f"(mean {100 * s['energy_mean']:.3f}%)  moment pooled {100 * s['moment_pooled_rms']:.3f}% "
              f"(mean {100 * s['moment_mean']:.3f}%)", flush=True)
        return s, rows

    # ---- operator: production mesh and fine-node query
    path = os.path.join(a.run_dir, U_ONLY_NAMES["PI baseline"])
    install_input_norm_for_checkpoint(path)
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(argparse.Namespace(**ck["args"]), device).to(dtype)
    model.load_state_dict(ck["model_state"])
    model.eval()
    u_op = [predict(model, C["geom_fine"], s["E_f_t"], s["nu_f_t"], s["phi_t"]) for s in C["samples"][:n]]
    out["operator_production_mesh"], _ = score(u_op, C["fine_resolution"], C["samples"], C["geom_fine"], "operator on 6,840")
    # fine-node query: displacement and scalars on the reference mesh itself
    rows = []
    for i, s in enumerate(R["samples"]):
        u = predict(model, R["geom_fine"], s["E_f_t"], s["nu_f_t"], s["phi_t"])
        e, m = scalars(u, s, R["geom_fine"])
        rows.append({"disp": float(torch.sqrt(torch.mean(torch.sum((u - refs[i]["u"]) ** 2, dim=2)))
                                   / torch.sqrt(torch.mean(torch.sum(refs[i]["u"] ** 2, dim=2)))),
                     "energy": e, "energy_ref": refs[i]["energy"], "moment": m, "moment_ref": refs[i]["moment"]})
    out["operator_fine_query"] = summarise(rows)
    q = out["operator_fine_query"]
    print(f"R47 operator fine-node query: disp {100 * q['disp_mean']:.3f}%  energy pooled {100 * q['energy_pooled_rms']:.3f}%  "
          f"moment pooled {100 * q['moment_pooled_rms']:.3f}%   (submitted: 2.03 / 2.30 / 2.22)", flush=True)
    s0 = C["samples"][0]
    out["operator_timing_production"] = time_forward(model, C["geom_fine"], s0["E_f_t"], s0["nu_f_t"], s0["phi_t"], 10, 50, device)
    s0 = R["samples"][0]
    out["operator_timing_reference_nodes"] = time_forward(model, R["geom_fine"], s0["E_f_t"], s0["nu_f_t"], s0["phi_t"], 5, 20, device)
    print(f"R47 operator time: production {out['operator_timing_production']['median_ms']:.2f} ms, "
          f"reference nodes {out['operator_timing_reference_nodes']['median_ms']:.2f} ms", flush=True)
    json.dump(out, open(os.path.join(a.out_dir, "r47_breakeven.json"), "w"), indent=1)

    # ---- FEM ladder + production mesh, solved now on this device
    meshes = [(4 * k + 1, 2 * k, 4 * k - 1) for k in a.ladder_k] + [tuple(a.production)]
    out["fem"] = {}
    for res in meshes:
        n_el = (res[0] - 1) * (res[1] - 1) * (res[2] - 1)
        cache = os.path.join(a.out_dir, f"fem_{res[0]}_{res[1]}_{res[2]}.cache.pt")
        F = generate_fine_reference(hold, res, n, device, dtype, cache_path=cache, require_region_mask=False)
        u_list = [s["u_true_f"] for s in F["samples"]]
        s, _ = score(u_list, F["fine_resolution"], F["samples"], F["geom_fine"], f"FEM {n_el:,} el.")
        times = [x["elapsed_s"] for x in F["samples"]]
        s.update({"n_elements": n_el, "resolution": list(res), "solve_s_median": float(np.median(times)),
                  "solve_s_mean": float(np.mean(times)), "solve_s_all": times})
        out["fem"][str(n_el)] = s
        print(f"R47 FEM {n_el:,} el.: solve median {s['solve_s_median']:.3f} s", flush=True)
        json.dump(out, open(os.path.join(a.out_dir, "r47_breakeven.json"), "w"), indent=1)

    # ---- matching and break-even (operator in the production-mesh configuration)
    t_op = out["operator_timing_production"]["median_ms"] / 1000.0
    op = out["operator_production_mesh"]
    ladder = sorted((v for k, v in out["fem"].items() if tuple(v["resolution"]) != tuple(a.production)),
                    key=lambda v: v["n_elements"])
    prod = out["fem"][str((a.production[0] - 1) * (a.production[1] - 1) * (a.production[2] - 1))]
    table = {"resolution_matched": {"n_elements": prod["n_elements"], "fem_s": prod["solve_s_median"],
                                    "speedup": prod["solve_s_median"] / t_op,
                                    "break_even": TRAINING_SECONDS / (prod["solve_s_median"] - t_op)}}
    for qty, key in (("displacement", "disp_mean"), ("energy", "energy_pooled_rms"), ("moment", "moment_pooled_rms")):
        hit = next((v for v in ladder if v[key] <= op[key]), None)
        row = {"operator_error": op[key], "metric": key}
        if hit is None:
            row.update({"matched": None, "note": "operator more accurate than every ladder mesh below the reference"})
        else:
            row.update({"matched_n_elements": hit["n_elements"], "matched_error": hit[key], "fem_s": hit["solve_s_median"],
                        "speedup": hit["solve_s_median"] / t_op,
                        "break_even": TRAINING_SECONDS / (hit["solve_s_median"] - t_op)})
        table[qty] = row
    out["table30"] = table
    out["seconds_total"] = None
    json.dump(out, open(os.path.join(a.out_dir, "r47_breakeven.json"), "w"), indent=1)
    print("T30 " + json.dumps(table), flush=True)
    for k, v in sorted(out["fem"].items(), key=lambda kv: kv[1]["n_elements"]):
        print(f"LAD {v['n_elements']:>7,} el.  disp {100 * v['disp_mean']:.3f}%  energy {100 * v['energy_pooled_rms']:.3f}%  "
              f"moment {100 * v['moment_pooled_rms']:.3f}%  solve {v['solve_s_median']:.3f} s")


if __name__ == "__main__":
    main()
