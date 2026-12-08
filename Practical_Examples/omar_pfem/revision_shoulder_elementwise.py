"""Crashtral-style element-wise comparison at the groove shoulders, and absolute errors of the shoulder check (8 Dec 2026).

Descriptive (no hypothesis; nothing is scored). Complements revision_shoulder_check (common-point measures) with the
simpler element-wise measure that Professor Rabczuk suggested keeping (reply of 7 Dec 2026), now also in the shoulder
spheres, and prints the absolute (unnormalised) errors that the shoulder check stored in its JSON.

Element-wise measure: exactly the D.2 construction of revision_b3_eval (element-averaged von Mises stress = volume-weighted
mean over the element's Gauss points; element-maximum = largest Gauss-point value), relative L2 over the elements of a
region, per sample, then the mean over samples. A region's elements are those with at least one Gauss point inside the
sphere (bottom, lower shoulder, upper shoulder; centres and radius 2*rho of revision_groove_check), as for the paper's
region. Also reported: the RMS of the element-averaged von Mises error over the region (absolute, units of E) and that RMS
divided by the body-mean von Mises stress of the reference.

Comparisons (as in D.2): on the 6,840-element mesh, operator vs FEM on the same mesh; against the 950,400 and Q20
references, operator queried at the reference nodes ("query") and production prediction transferred to them
("transfer"), plus the FEM 6,840 solution transferred (baseline).

    python -m omar_pfem.revision_shoulder_elementwise --run_dir /scratch/gole3157/pfem_run \
        --shoulder_json /scratch/gole3157/pfem_run/revision_2026_12/shoulder_check.json --out_json OUT.json
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from omar_pfem.revision_b3_eval import (load_references, gauss_positions, cauchy_all, element_vm, von_mises, predict,
                                        transfer_structured, transfer_to_nodes, U_ONLY_NAMES)
from omar_pfem.revision_shoulder_check import CHECKPOINTS, CENTRES, SHORT
from omar_pfem.train_B3 import build_model
from omar_pfem.train_B1 import install_input_norm_for_checkpoint
from omar_pfem.evaluate_B3_qois_finer import FINE_RESOLUTION_STRESS, FINE_RESOLUTION_DISP_ENERGY_REACTION
from omar_pfem.data.data_generate_B3 import groove_radius_of_curvature
from omar_pfem.data.data_generate_B3_dataset import GROOVE_DEPTH, GROOVE_HALF_WIDTH


def region_masks(geom, radius):
    pos = gauss_positions(geom)
    out = {}
    for k, c in CENTRES.items():
        d = torch.linalg.norm(pos - torch.tensor(c, dtype=pos.dtype, device=pos.device), dim=-1)
        out[k] = (d < radius).any(1)
    out["body"] = torch.ones(geom["n_elements"], dtype=torch.bool, device=pos.device)
    return out


def metrics(sig_p, w, ref, masks, glob):
    a_p, m_p, vol = element_vm(sig_p, w)
    a_r, m_r = ref
    out = {}
    for k, sel in masks.items():
        da, dm = (a_p - a_r)[sel], (m_p - m_r)[sel]
        rms = float(torch.sqrt((da * da).mean()))
        out[k] = {"avg_vm_rel_l2": float(torch.sqrt((da * da).sum() / (a_r[sel] ** 2).sum())),
                  "max_vm_rel_l2": float(torch.sqrt((dm * dm).sum() / (m_r[sel] ** 2).sum())),
                  "avg_vm_abs_rms": rms, "avg_vm_abs_rms_over_body_mean_vm": rms / glob,
                  "n_elements": int(sel.sum())}
    return out


def print_absolute(path):
    """Absolute errors (units of E) of the shoulder check, means over the samples, from its JSON."""
    if not path or not os.path.exists(path):
        print(f"AB shoulder_check.json not found at {path}")
        return
    sc = json.load(open(path))
    rows = sc["rows"]
    print(f"AB body-mean vM (reference, mean over samples): " + " ".join(
        f"{t} {np.mean([r['body_mean_vm'][t] for r in rows]):.4g}" for t in rows[0]["body_mean_vm"]))
    for ref in ("FEM 950,400", "FEM Q20"):
        for lbl in rows[0]["errors"]:
            if lbl == ref:
                continue
            parts = lbl.split(" | ")
            name = f"{SHORT.get(parts[0], parts[0])} {parts[1]}" if len(parts) == 2 else lbl
            msg = " | ".join(f"{k} vM_rms {np.mean([r['errors'][lbl][ref][k]['abs_vm_rms'] for r in rows]):.4g} "
                             f"full_rms {np.mean([r['errors'][lbl][ref][k]['abs_full_rms'] for r in rows]):.4g}"
                             for k in CENTRES)
            print(f"AB vs {ref} :: {name} :: {msg}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--shoulder_json", default=None)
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
    print_absolute(a.shoulder_json)

    refs = load_references(a, device, dtype)
    n = min(len(refs[t]["samples"]) for t in refs)
    radius = 2.0 * groove_radius_of_curvature(GROOVE_DEPTH, GROOVE_HALF_WIDTH)
    coarse = refs["coarse"]
    gc = coarse["geom_fine"]
    res_c = tuple(coarse["fine_resolution"])
    tags = ("coarse", "fine", "q20")
    masks = {t: region_masks(refs[t]["geom_fine"], radius) for t in tags}
    out = {"radius": radius, "centres": CENTRES, "n_samples": n,
           "n_region_elements": {t: {k: int(m.sum()) for k, m in masks[t].items()} for t in tags}, "rows": []}
    print("EW region elements " + json.dumps(out["n_region_elements"]), flush=True)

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

    for i in range(n):
        row = {"sample": i, "results": {}}
        ref_vm, ref_w, glob = {}, {}, {}
        for t in tags:
            s = refs[t]["samples"][i]
            sig, w = cauchy_all(s["u_true_f"], s["E_f_t"], s["nu_f_t"], refs[t]["geom_fine"])
            a_r, m_r, _ = element_vm(sig, w)
            ref_vm[t], ref_w[t] = (a_r, m_r), w
            glob[t] = float((von_mises(sig) * w).sum() / w.sum())
            del sig
        row["body_mean_vm"] = glob
        uc_fem = coarse["samples"][i]["u_true_f"]
        sc = coarse["samples"][i]

        def to_ref(u_c, t):
            g = refs[t]["geom_fine"]
            return (transfer_structured(u_c, res_c, tuple(refs[t]["fine_resolution"]), device, dtype) if t == "fine"
                    else transfer_to_nodes(u_c, res_c, g, device, dtype))

        for t in ("fine", "q20"):
            s = refs[t]["samples"][i]
            sig, _ = cauchy_all(to_ref(uc_fem, t), s["E_f_t"], s["nu_f_t"], refs[t]["geom_fine"])
            row["results"][f"FEM 6,840 | transfer {t}"] = metrics(sig, ref_w[t], ref_vm[t], masks[t], glob[t])
            del sig
        for name, (path, m) in models.items():
            install_input_norm_for_checkpoint(path)
            u_c = predict(m, gc, sc["E_f_t"], sc["nu_f_t"], sc["phi_t"])
            sig, _ = cauchy_all(u_c, sc["E_f_t"], sc["nu_f_t"], gc)
            row["results"][f"{name} | same mesh 6,840"] = metrics(sig, ref_w["coarse"], ref_vm["coarse"], masks["coarse"], glob["coarse"])
            for t in ("fine", "q20"):
                s, g = refs[t]["samples"][i], refs[t]["geom_fine"]
                for var, u in (("query", predict(m, g, s["E_f_t"], s["nu_f_t"], s["phi_t"])), ("transfer", to_ref(u_c, t))):
                    sig, _ = cauchy_all(u, s["E_f_t"], s["nu_f_t"], g)
                    row["results"][f"{name} | {var} {t}"] = metrics(sig, ref_w[t], ref_vm[t], masks[t], glob[t])
                    del sig
        out["rows"].append(row)
        json.dump(out, open(a.out_json, "w"), indent=1)
        print(f"sample {i} done ({time.time() - t0:.0f} s)", flush=True)

    out["seconds"] = time.time() - t0
    json.dump(out, open(a.out_json, "w"), indent=1)
    rows = out["rows"]
    for lbl in rows[0]["results"]:
        parts = lbl.split(" | ")
        name = f"{SHORT.get(parts[0], parts[0])} {parts[1]}"
        msg = " | ".join(
            f"{k} avg {100 * np.mean([r['results'][lbl][k]['avg_vm_rel_l2'] for r in rows]):.3g} "
            f"max {100 * np.mean([r['results'][lbl][k]['max_vm_rel_l2'] for r in rows]):.3g} "
            f"abs {np.mean([r['results'][lbl][k]['avg_vm_abs_rms'] for r in rows]):.3g} "
            f"glob {100 * np.mean([r['results'][lbl][k]['avg_vm_abs_rms_over_body_mean_vm'] for r in rows]):.3g}"
            for k in ("bottom", "shoulder_low", "shoulder_high", "body"))
        print(f"EW {name} :: {msg}")


if __name__ == "__main__":
    main()
