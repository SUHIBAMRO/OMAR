"""Groove check (pre-registered in revision_results/groove_check_preregistration.json, G1-G3), 6 Dec 2026.

All 10 cached samples, all Gauss points, 950,400-element and Q20 references:
  * mean von Mises stress (volume-weighted) in the paper's evaluation sphere at the groove bottom, in spheres of the
    same radius at the two shoulders (0.50, 0, 0.35) and (0.50, 0, 0.65), and over the whole body;
  * location of the largest von Mises stress in the groove neighbourhood (r < 0.60, |z - 0.5| < 0.25);
  * errors of the physics-informed baseline and three other checkpoints (queried at the reference nodes) and of the
    FEM 6,840 solution (transferred) in each sphere: the paper's full-tensor field error (Eq. 10) and the
    volume-weighted relative L2 error of von Mises.

    python -m omar_pfem.revision_groove_check --run_dir /scratch/gole3157/pfem_run --out_json OUT.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from omar_pfem.revision_b3_eval import (load_references, gauss_positions, cauchy_all, von_mises, predict,
                                        transfer_structured, transfer_to_nodes, U_ONLY_NAMES)
from omar_pfem.train_B3 import build_model
from omar_pfem.train_B1 import install_input_norm_for_checkpoint
from omar_pfem.evaluate_B3_qois import cauchy_field_rel_from_full
from omar_pfem.evaluate_B3_qois_finer import FINE_RESOLUTION_STRESS, FINE_RESOLUTION_DISP_ENERGY_REACTION
from omar_pfem.data.data_generate_B3 import groove_radius_of_curvature
from omar_pfem.data.data_generate_B3_dataset import GROOVE_DEPTH, GROOVE_HALF_WIDTH

CHECKPOINTS = ("PI baseline", "Item 2, local-integration-refinement (seed 1, paper's headline run)",
               "Item 4, DD rel_l2 @ N=200 (break-even baseline)", "Item 4, DD hybrid")
CENTRES = {"bottom": (0.30, 0.0, 0.50), "shoulder_low": (0.50, 0.0, 0.35), "shoulder_high": (0.50, 0.0, 0.65)}


def sphere(pos, c, radius):
    return torch.linalg.norm(pos - torch.tensor(c, dtype=pos.dtype, device=pos.device), dim=-1) < radius


def errors(sig_p, sig_r, w, masks):
    out = {}
    vm_p, vm_r = von_mises(sig_p), von_mises(sig_r)
    for k, m in masks.items():
        f = cauchy_field_rel_from_full(sig_r[m][None], w[m], sig_p[m][None])[0]
        e = torch.sqrt((w[m] * (vm_p[m] - vm_r[m]) ** 2).sum() / (w[m] * vm_r[m] ** 2).sum())
        out[k] = {"field_rel": float(f), "vm_rel_l2": float(e)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--n_samples", type=int, default=10)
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
    res_c = tuple(refs["coarse"]["fine_resolution"])
    out = {"radius": radius, "centres": CENTRES, "n_samples": n, "refs": {}}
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
    for tag in [t for t in ("fine", "q20") if t in refs]:
        ref = refs[tag]
        g = ref["geom_fine"]
        pos = gauss_positions(g)
        masks = {k: sphere(pos, c, radius) for k, c in CENTRES.items()}
        r = torch.sqrt(pos[..., 0] ** 2 + pos[..., 1] ** 2)
        neigh = (r < 0.60) & ((pos[..., 2] - 0.5).abs() < 0.25)
        rows = []
        for i in range(n):
            s = ref["samples"][i]
            sig_r, w = cauchy_all(s["u_true_f"], s["E_f_t"], s["nu_f_t"], g)
            vm = von_mises(sig_r)
            body = float((vm * w).sum() / w.sum())
            row = {"sample": i, "phi": s["phi"], "body_mean_vm": body,
                   "mean_vm": {k: float((vm[m] * w[m]).sum() / w[m].sum()) for k, m in masks.items()},
                   "n_gauss": {k: int(m.sum()) for k, m in masks.items()}}
            vmn = torch.where(neigh, vm, torch.full_like(vm, -1.0))
            j = int(torch.argmax(vmn))
            p = pos.reshape(-1, 3)[j]
            row["neigh_max"] = {"vm": float(vm.reshape(-1)[j]), "r": float(torch.sqrt(p[0] ** 2 + p[1] ** 2)),
                                "z": float(p[2]), "theta": float(torch.atan2(p[1], p[0]))}
            row["errors"] = {}
            for name, (path, m) in models.items():
                install_input_norm_for_checkpoint(path)
                u = predict(m, g, s["E_f_t"], s["nu_f_t"], s["phi_t"])
                sig_p, _ = cauchy_all(u, s["E_f_t"], s["nu_f_t"], g)
                row["errors"][name] = errors(sig_p, sig_r, w, masks)
            uc = refs["coarse"]["samples"][i]["u_true_f"]
            ut = (transfer_structured(uc, res_c, tuple(ref["fine_resolution"]), device, dtype) if tag == "fine"
                  else transfer_to_nodes(uc, res_c, g, device, dtype))
            sig_f, _ = cauchy_all(ut, s["E_f_t"], s["nu_f_t"], g)
            row["errors"]["FEM 6,840 (transferred)"] = errors(sig_f, sig_r, w, masks)
            rows.append(row)
            del sig_r, sig_p, sig_f
            print(f"{tag} sample {i}: body {body:.2f}  bottom {row['mean_vm']['bottom']:.3f}  shoulders "
                  f"{row['mean_vm']['shoulder_low']:.2f}/{row['mean_vm']['shoulder_high']:.2f}  max at r={row['neigh_max']['r']:.3f} "
                  f"z={row['neigh_max']['z']:.3f}", flush=True)
        out["refs"][tag] = rows
        json.dump(out, open(a.out_json, "w"), indent=1)
    # pre-registered scoring
    pre = {}
    allrows = [(t, r) for t in out["refs"] for r in out["refs"][t]]
    pre["G1"] = all(r["mean_vm"]["bottom"] < 0.05 * r["body_mean_vm"] for _, r in allrows)
    pre["G2"] = all(0.12 <= abs(r["neigh_max"]["z"] - 0.5) <= 0.18 and 0.45 <= r["neigh_max"]["r"] <= 0.55 for _, r in allrows)
    g3 = {}
    for t in out["refs"]:
        v = [r["errors"]["PI baseline"]["shoulder_low"]["field_rel"] for r in out["refs"][t] if "PI baseline" in r["errors"]]
        g3[t] = float(np.mean(v)) if v else None
    pre["G3"] = all(x is not None and x < 1.0 for x in g3.values())
    out["score"] = {"G1": pre["G1"], "G2": pre["G2"], "G3": pre["G3"], "G3_values": g3}
    out["seconds"] = time.time() - t0
    json.dump(out, open(a.out_json, "w"), indent=1)
    print(json.dumps(out["score"]), flush=True)
    for t in out["refs"]:
        R = out["refs"][t]
        ratio = [r["mean_vm"]["bottom"] / r["body_mean_vm"] for r in R]
        print(f"GC {t} bottom/body vm ratio min {min(ratio):.4f} max {max(ratio):.4f}; shoulder_low/body "
              f"{np.mean([r['mean_vm']['shoulder_low'] / r['body_mean_vm'] for r in R]):.3f}; max-at-shoulder "
              f"{sum(0.12 <= abs(r['neigh_max']['z'] - 0.5) <= 0.18 and 0.45 <= r['neigh_max']['r'] <= 0.55 for r in R)}/{len(R)}")
        for name in R[0]["errors"]:
            msg = " ".join(f"{k} f {100 * np.mean([r['errors'][name][k]['field_rel'] for r in R]):.3g} "
                           f"vm {100 * np.mean([r['errors'][name][k]['vm_rel_l2'] for r in R]):.3g}" for k in CENTRES)
            print(f"GC {t} {name[:28]}: {msg}")


if __name__ == "__main__":
    main()
