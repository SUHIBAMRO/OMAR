"""Is the 43,400-element reference converged enough for the B3 accuracy-matched speed-up? (11 Dec 2026)

Requested by Professor Rabczuk (reply of 11 Dec 2026). Pre-registration: revision_results/refcheck_preregistration.json
(frozen before this script). Descriptive re-scoring, no new FEM solve and no training:

  * solutions: the FEM ladder (600, 3,240, 9,464, 20,808, 38,808 elements) and the production mesh (6,840) exactly as
    solved and timed in job 3610717 (caches in R47_DIR), the 43,400-element mesh, and the operator (PI baseline) on the
    production mesh;
  * references: 43,400 (reproduction of job 3610717), 950,400 (primary: finest mesh of the submitted mesh ladder) and
    the independent quadratic Q20 reference (47,040 elements);
  * displacement: mean over samples of the relative L2 error at the reference nodes after transfer with the coarse
    mesh's own (trilinear) shape functions; strain energy and reaction moment on each solution's own mesh, pooled RMS
    relative error against the value on the reference mesh (as in job 3610717);
  * matching: cheapest tested mesh whose own error is <= the operator's; times from job 3610717 (R47_DIR/r47_breakeven.json);
    if no tested mesh is as accurate, a lower bound against the finest tested mesh.

    python -m omar_pfem.revision_refcheck --run_dir /scratch/gole3157/pfem_run \
        --r47_dir /scratch/gole3157/pfem_run/revision_2026_12/r47_breakeven --out_dir OUT
"""
import argparse
import json
import os

import numpy as np
import torch

from omar_pfem.revision_b3_eval import predict, transfer_structured, transfer_to_nodes, U_ONLY_NAMES
from omar_pfem.revision_r47_breakeven import scalars, TRAINING_SECONDS, LADDER_K, PRODUCTION
from omar_pfem.train_B3 import build_model
from omar_pfem.train_B1 import install_input_norm_for_checkpoint
from omar_pfem.evaluate_B3_qois_finer import (generate_fine_reference, FINE_RESOLUTION_STRESS,
                                              FINE_RESOLUTION_DISP_ENERGY_REACTION)
from omar_pfem.evaluate_B3_fem_discretization_error import load_coarse_reference

QTY = (("displacement", "disp_mean"), ("energy", "energy_pooled_rms"), ("moment", "moment_pooled_rms"))


def n_el(res):
    return (res[0] - 1) * (res[1] - 1) * (res[2] - 1)


def need(path):
    if not os.path.exists(path):
        raise SystemExit(f"MISSING cache {path}: this job must not solve new references")
    return path


def rel_l2(u, t):
    return float(torch.sqrt(torch.mean(torch.sum((u - t) ** 2, dim=2))) / torch.sqrt(torch.mean(torch.sum(t ** 2, dim=2))))


def summarise(rows):
    out = {"disp_mean": float(np.mean([r["disp"] for r in rows])), "n": len(rows)}
    for q in ("energy", "moment"):
        p = np.array([r[q] for r in rows]); t = np.array([r[q + "_ref"] for r in rows])
        out[f"{q}_pooled_rms"] = float(np.sqrt(np.mean((p - t) ** 2)) / np.sqrt(np.mean(t ** 2)))
        out[f"{q}_mean"] = float(np.mean(np.abs(p - t) / np.abs(t)))
    return out


def match(op, ladder, t_op):
    """ladder: list of dicts with n_elements, solve_s_median and the error keys, any order."""
    lad = sorted(ladder, key=lambda v: v["n_elements"])
    table = {}
    for qty, key in QTY:
        hit = next((v for v in lad if v[key] <= op[key]), None)
        row = {"operator_error": op[key], "metric": key}
        if hit is None:
            top = lad[-1]
            row.update({"matched_n_elements": None, "lower_bound_vs_n_elements": top["n_elements"],
                        "fem_s": top["solve_s_median"], "speedup_lower_bound": top["solve_s_median"] / t_op,
                        "note": "operator more accurate than every tested mesh"})
        else:
            row.update({"matched_n_elements": hit["n_elements"], "matched_error": hit[key], "fem_s": hit["solve_s_median"],
                        "speedup": hit["solve_s_median"] / t_op,
                        "break_even": TRAINING_SECONDS / (hit["solve_s_median"] - t_op)})
        table[qty] = row
    return table


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--r47_dir", required=True, help="output folder of job 3610717 (fem_*.cache.pt, r47_breakeven.json)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_samples", type=int, default=10)
    ap.add_argument("--ladder_k", type=int, nargs="*", default=list(LADDER_K))
    ap.add_argument("--production", type=int, nargs=3, default=list(PRODUCTION))
    ap.add_argument("--mid_res", type=int, nargs=3, default=list(FINE_RESOLUTION_DISP_ENERGY_REACTION))
    ap.add_argument("--mid_label", default="43400")
    ap.add_argument("--fine_res", type=int, nargs=3, default=list(FINE_RESOLUTION_STRESS))
    ap.add_argument("--fine_label", default="950400")
    ap.add_argument("--q20_res", type=int, nargs=3, default=[41, 25, 50])
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    dtype = torch.float64
    hold = f"{a.run_dir}/b3_dataset_clean_holdout/dataset.h5"
    out = {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", "training_seconds": TRAINING_SECONDS}
    print("device", out["device"], flush=True)
    r47 = json.load(open(need(os.path.join(a.r47_dir, "r47_breakeven.json"))))
    t_op = r47["operator_timing_production"]["median_ms"] / 1000.0
    out["operator_time_s"] = t_op

    # ---- references (cached only)
    refs = {}
    pre = f"{a.run_dir}/b3_rabczuk_reeval_v2.json"
    refs["43400"] = generate_fine_reference(hold, tuple(a.mid_res), a.n_samples, device, dtype,
                                            cache_path=need(f"{pre}.fine_{a.mid_label}.cache.pt"), require_region_mask=False)
    refs["950400"] = generate_fine_reference(hold, tuple(a.fine_res), a.n_samples, device, dtype,
                                             cache_path=need(f"{pre}.fine_{a.fine_label}.cache.pt"), require_region_mask=False)
    from omar_pfem.evaluate_B3_qois_quadratic import generate_fine_reference_quadratic
    qr = tuple(a.q20_res)
    refs["q20"] = generate_fine_reference_quadratic(hold, qr, a.n_samples, device, dtype,
                                                    cache_path=need(f"{a.run_dir}/b3_quadratic_reference.json.fine_q20_{qr[0]}_{qr[1]}_{qr[2]}.cache.pt"))
    C = load_coarse_reference(hold, a.n_samples, device, dtype)
    n = min([a.n_samples, len(C["samples"])] + [len(r["samples"]) for r in refs.values()])
    idx = [s["sample_index"] for s in C["samples"][:n]]
    for k, r in refs.items():
        assert [s["sample_index"] for s in r["samples"][:n]] == idx, f"sample order mismatch ({k})"
    out["sample_index"] = [int(i) for i in idx]
    ref_scalars = {k: [scalars(r["samples"][i]["u_true_f"], r["samples"][i], r["geom_fine"]) for i in range(n)]
                   for k, r in refs.items()}

    def disp_to(u, res, tag, i):
        r = refs[tag]
        if tag == "q20":
            ut = transfer_to_nodes(u, tuple(res), r["geom_fine"], device, dtype)
        else:
            ut = transfer_structured(u, tuple(res), tuple(r["fine_resolution"]), device, dtype)
        return rel_l2(ut, r["samples"][i]["u_true_f"])

    def score(name, u_list, res, samples, geom, targets):
        own = [scalars(u_list[i], samples[i], geom) for i in range(n)]
        res_out = {}
        for tag in targets:
            rows = [{"disp": disp_to(u_list[i], res, tag, i), "energy": own[i][0], "energy_ref": ref_scalars[tag][i][0],
                     "moment": own[i][1], "moment_ref": ref_scalars[tag][i][1]} for i in range(n)]
            s = summarise(rows)
            res_out[tag] = s
            print(f"RC {name} vs {tag}: disp {100 * s['disp_mean']:.3f}%  energy {100 * s['energy_pooled_rms']:.3f}%  "
                  f"moment {100 * s['moment_pooled_rms']:.3f}%   (means: energy {100 * s['energy_mean']:.3f}%, "
                  f"moment {100 * s['moment_mean']:.3f}%)", flush=True)
        return res_out

    targets = ("43400", "950400", "q20")
    # ---- reference against reference
    out["ref_vs_ref"] = {}
    m = refs["43400"]
    out["ref_vs_ref"]["43400"] = score("FEM 43,400", [s["u_true_f"] for s in m["samples"][:n]], m["fine_resolution"],
                                       m["samples"], m["geom_fine"], ("950400", "q20"))
    f = refs["950400"]
    out["ref_vs_ref"]["950400"] = score("FEM 950,400", [s["u_true_f"] for s in f["samples"][:n]], f["fine_resolution"],
                                        f["samples"], f["geom_fine"], ("q20",))
    json.dump(out, open(os.path.join(a.out_dir, "refcheck.json"), "w"), indent=1)

    # ---- operator on the production mesh
    path = os.path.join(a.run_dir, U_ONLY_NAMES["PI baseline"])
    install_input_norm_for_checkpoint(path)
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(argparse.Namespace(**ck["args"]), device).to(dtype)
    model.load_state_dict(ck["model_state"])
    model.eval()
    u_op = [predict(model, C["geom_fine"], s["E_f_t"], s["nu_f_t"], s["phi_t"]) for s in C["samples"][:n]]
    out["operator"] = score("operator on 6,840", u_op, C["fine_resolution"], C["samples"], C["geom_fine"], targets)
    del model

    # ---- FEM ladder and production mesh (caches of job 3610717)
    out["fem"] = {}
    meshes = [(4 * k + 1, 2 * k, 4 * k - 1) for k in a.ladder_k] + [tuple(a.production)]
    for res in meshes:
        F = generate_fine_reference(hold, res, n, device, dtype, require_region_mask=False,
                                    cache_path=need(os.path.join(a.r47_dir, f"fem_{res[0]}_{res[1]}_{res[2]}.cache.pt")))
        assert [s["sample_index"] for s in F["samples"][:n]] == idx, f"sample order mismatch (FEM {res})"
        sc = score(f"FEM {n_el(res):,}", [s["u_true_f"] for s in F["samples"][:n]], F["fine_resolution"],
                   F["samples"], F["geom_fine"], targets)
        t = r47["fem"][str(n_el(res))]
        out["fem"][str(n_el(res))] = {"n_elements": n_el(res), "resolution": list(res),
                                      "solve_s_median": t["solve_s_median"], "scores": sc}
        del F
        json.dump(out, open(os.path.join(a.out_dir, "refcheck.json"), "w"), indent=1)

    # ---- P0: reproduction of job 3610717 against 43,400
    diffs = []
    for k, v in out["fem"].items():
        for _, key in QTY:
            diffs.append(abs(v["scores"]["43400"][key] - r47["fem"][k][key]) / max(abs(r47["fem"][k][key]), 1e-30))
    for _, key in QTY:
        diffs.append(abs(out["operator"]["43400"][key] - r47["operator_production_mesh"][key])
                     / max(abs(r47["operator_production_mesh"][key]), 1e-30))
    out["P0_max_rel_diff_vs_job_3610717"] = float(max(diffs))
    print(f"RC P0 reproduction of job 3610717: max relative difference {max(diffs):.2e}", flush=True)

    # ---- matching against each reference
    out["matching"] = {}
    for tag in targets:
        lad = [{"n_elements": v["n_elements"], "solve_s_median": v["solve_s_median"], **v["scores"][tag]}
               for v in out["fem"].values()]
        tab = match(out["operator"][tag], lad, t_op)
        out["matching"][tag] = tab
        print(f"RCM {tag} " + json.dumps(tab), flush=True)
        for qty, row in tab.items():
            if row.get("matched_n_elements"):
                print(f"RCT {tag} {qty}: operator {100 * row['operator_error']:.3f}% -> {row['matched_n_elements']:,} el. "
                      f"({100 * row['matched_error']:.3f}%), FEM {row['fem_s']:.3f} s, speed-up {row['speedup']:.1f}x, "
                      f"break-even {row['break_even']:.0f}", flush=True)
            else:
                print(f"RCT {tag} {qty}: operator {100 * row['operator_error']:.3f}% more accurate than every tested mesh; "
                      f"speed-up >= {row['speedup_lower_bound']:.1f}x (vs {row['lower_bound_vs_n_elements']:,} el.)", flush=True)
    json.dump(out, open(os.path.join(a.out_dir, "refcheck.json"), "w"), indent=1)
    print("RC done", flush=True)


if __name__ == "__main__":
    main()
