"""Comparison against the mixed displacement-pressure B3 reference (12 Dec 2026).

Scores revision_results/mixed_up_preregistration.json (MX1-MX4) from the outputs of revision_mixed_up (one folder per
sample with mixed_s<S>_<level>.npz: Cauchy stress and pressure at the shoulder check's common points). The
displacement-based references (43,400, 950,400, Q20), the production FEM solution and the physics-informed operator
(on the production mesh and queried at the 950,400 and Q20 nodes) are evaluated at the SAME points with
revision_shoulder_check's own routines; the evaluation set is restricted exactly as in the shoulder check (points
inside the 43,400, 950,400 and Q20 meshes). No new FEM solve, no training.

    python -m omar_pfem.revision_mixed_compare --run_dir /scratch/gole3157/pfem_run \
        --mixed_dir /scratch/gole3157/pfem_run/revision_2026_12/mixed_up --out_json OUT/mixed_compare.json
"""
import argparse
import json
import os

import numpy as np
import torch

from omar_pfem.revision_b3_eval import load_references, cauchy_all, von_mises, predict, U_ONLY_NAMES
from omar_pfem.revision_shoulder_check import (common_points, locate, point_operator, stress_at_points, measures,
                                               values, CENTRES, FEM_LABELS)
from omar_pfem.train_B3 import build_model
from omar_pfem.train_B1 import install_input_norm_for_checkpoint
from omar_pfem.evaluate_B3_qois_finer import FINE_RESOLUTION_STRESS, FINE_RESOLUTION_DISP_ENERGY_REACTION
from omar_pfem.data.data_generate_B3 import groove_radius_of_curvature
from omar_pfem.data.data_generate_B3_dataset import GROOVE_DEPTH, GROOVE_HALF_WIDTH

SH = ("shoulder_low", "shoulder_high")


def lvl(res):
    return f"{res[0]}_{res[1]}_{res[2]}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--mixed_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--samples", type=int, nargs="*", default=[2, 7, 9])
    ap.add_argument("--levels", type=str, default="21,13,26;31,19,38;41,25,50;51,31,62")
    ap.add_argument("--n_per_radius", type=int, default=10)
    ap.add_argument("--fine_res", type=int, nargs=3, default=list(FINE_RESOLUTION_STRESS))
    ap.add_argument("--fine_label", default="950400")
    ap.add_argument("--mid_res", type=int, nargs=3, default=list(FINE_RESOLUTION_DISP_ENERGY_REACTION))
    ap.add_argument("--mid_label", default="43400")
    ap.add_argument("--q20_res", type=int, nargs="*", default=[41, 25, 50])
    ap.add_argument("--test_relax_region_check", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    levels = [tuple(int(x) for x in s.split(",")) for s in a.levels.split(";")]
    a.ref_json = f"{a.run_dir}/b3_rabczuk_reeval_v2.json"
    a.q20_json = f"{a.run_dir}/b3_quadratic_reference.json"
    a.n_samples = max(a.samples) + 1
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    dtype = torch.float64
    os.makedirs(os.path.dirname(a.out_json) or ".", exist_ok=True)
    refs = load_references(a, device, dtype)
    radius = 2.0 * groove_radius_of_curvature(GROOVE_DEPTH, GROOVE_HALF_WIDTH)
    pts_all, lab_all, wpt = common_points(radius, a.n_per_radius)
    loc = {t: locate(pts_all, refs[t]["geom_fine"]) for t in ("coarse", "mid", "fine", "q20")}
    keep = (loc["mid"][2] & loc["fine"][2] & loc["q20"][2]).numpy()
    pts, lab = pts_all[keep], lab_all[keep]
    masks = {k: torch.tensor(lab == k, device=device) for k in CENTRES}
    w = torch.full((len(pts),), wpt, dtype=dtype, device=device)
    ops = {t: point_operator(refs[t]["geom_fine"], loc[t][0][keep], loc[t][1][keep], device, dtype) for t in loc}
    out = {"n_points_kept_per_sphere": {k: int((lab == k).sum()) for k in CENTRES}, "levels": [list(l) for l in levels],
           "samples": a.samples, "rows": []}
    print("MC points " + json.dumps(out["n_points_kept_per_sphere"]), flush=True)

    path = os.path.join(a.run_dir, U_ONLY_NAMES["PI baseline"])
    install_input_norm_for_checkpoint(path)
    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_model(argparse.Namespace(**ck["args"]), device).to(dtype)
    model.load_state_dict(ck["model_state"])
    model.eval()

    for si in a.samples:
        sols = {}
        for tag in ("coarse", "mid", "fine", "q20"):
            s = refs[tag]["samples"][si]
            assert s["sample_index"] == si
            sols[FEM_LABELS[tag]] = stress_at_points(s["u_true_f"], s["E_f_t"], s["nu_f_t"], ops[tag], refs[tag]["geom_fine"])
        for tag, lbl in (("coarse", "PI | on 6,840"), ("fine", "PI | query 950,400"), ("q20", "PI | query Q20")):
            s, g = refs[tag]["samples"][si], refs[tag]["geom_fine"]
            u = predict(model, g, s["E_f_t"], s["nu_f_t"], s["phi_t"])
            sols[lbl] = stress_at_points(u, s["E_f_t"], s["nu_f_t"], ops[tag], g)
        present = []
        for res in levels:
            f = os.path.join(a.mixed_dir, f"s{si}", f"mixed_s{si}_{lvl(res)}.npz")
            if not os.path.exists(f):
                continue
            d = np.load(f)
            assert np.allclose(d["points"], pts_all), "mixed points differ from the common points"
            sols[f"mixed {lvl(res)}"] = torch.tensor(d["sigma"][keep], dtype=dtype, device=device)
            present.append(res)
        s = refs["fine"]["samples"][si]
        sig, wg = cauchy_all(s["u_true_f"], s["E_f_t"], s["nu_f_t"], refs["fine"]["geom_fine"])
        glob = float((von_mises(sig) * wg).sum() / wg.sum())
        del sig, wg
        row = {"sample": si, "mixed_levels_present": [list(r) for r in present], "body_mean_vm_950400": glob,
               "values": {l: {k: values(sg[m], w[m]) for k, m in masks.items()} for l, sg in sols.items()},
               "errors": {}}
        if present:
            top = f"mixed {lvl(present[-1])}"
            for ref in (top, FEM_LABELS["fine"], FEM_LABELS["q20"]):
                row["errors"][ref] = {l: {k: measures(sg[m], sols[ref][m], w[m], glob) for k, m in masks.items()}
                                      for l, sg in sols.items() if l != ref}
            row["finest_mixed"] = top
        out["rows"].append(row)
        json.dump(out, open(a.out_json, "w"), indent=1)
        if present:
            e = row["errors"][top]
            for l in e:
                print(f"MC s{si} vs {top} :: {l} :: " + " | ".join(
                    f"{k} full {100 * e[l][k]['rel_full']:.3g} dev {100 * e[l][k]['rel_dev']:.3g} hyd "
                    f"{100 * e[l][k]['hyd_share']:.0f}% vm {100 * e[l][k]['rel_vm']:.3g}" for k in CENTRES), flush=True)
            v = row["values"]
            print(f"MC s{si} values shoulder_low: " + "; ".join(f"{l} vM {v[l]['shoulder_low']['mean_vm']:.4g} p "
                                                            f"{v[l]['shoulder_low']['mean_p']:.4g}" for l in v), flush=True)

    # ---------------- pre-registered scoring (each sample individually)
    def err(row, ref, lbl, k, key):
        return row["errors"][ref][lbl][k][key]

    rows = [r for r in out["rows"] if len(r["mixed_levels_present"]) == len(levels)]
    score = {"n_samples_with_all_levels": len(rows)}
    if rows:
        L2, L3 = f"mixed {lvl(levels[-2])}", f"mixed {lvl(levels[-1])}"
        mx1 = all(err(r, L3, L2, k, "rel_full") < 0.10 for r in rows for k in SH)
        # pressure difference between L2 and L3 (relative L2 of p = -tr(sigma)/3 over the points)
        pdiff = {}
        for r in rows:
            si = r["sample"]
            for k in SH:
                d2 = np.load(os.path.join(a.mixed_dir, f"s{si}", f"mixed_s{si}_{lvl(levels[-2])}.npz"))["sigma"][keep]
                d3 = np.load(os.path.join(a.mixed_dir, f"s{si}", f"mixed_s{si}_{lvl(levels[-1])}.npz"))["sigma"][keep]
                m = lab == k
                p2 = -np.trace(d2[m], axis1=1, axis2=2) / 3
                p3 = -np.trace(d3[m], axis1=1, axis2=2) / 3
                pdiff[f"s{si}_{k}"] = float(np.linalg.norm(p2 - p3) / np.linalg.norm(p3))
        mx1 = mx1 and all(v < 0.10 for v in pdiff.values())
        fine = FEM_LABELS["fine"]
        mx2 = all(err(r, L3, fine, k, "rel_vm") < 0.10 for r in rows for k in SH)
        mx3 = all(err(r, L3, fine, k, "rel_full") > 0.20 and err(r, L3, fine, k, "hyd_share") > 0.80 for r in rows for k in SH)
        mx4 = all(err(r, L3, "PI | query 950,400", k, "rel_full") > 0.50 for r in rows for k in SH)
        score.update({"MX1": bool(mx1), "MX2": bool(mx2), "MX3": bool(mx3), "MX4": bool(mx4),
                      "pressure_rel_diff_L2_vs_L3": pdiff,
                      "full_rel_diff_L2_vs_L3": {f"s{r['sample']}_{k}": err(r, L3, L2, k, "rel_full") for r in rows for k in SH}})
    out["score"] = score
    json.dump(out, open(a.out_json, "w"), indent=1)
    print("MC score " + json.dumps(score), flush=True)


if __name__ == "__main__":
    main()
