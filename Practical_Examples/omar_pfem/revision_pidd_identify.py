"""Identify which (geometry, material) case each uploaded dataset belongs to, from its content alone.

The six datasets are all called hyperelastic_training_data_q4.npz on Google Drive, so their names after download
carry no information. Geometry follows from the stored keys (B2 has inner_edges). The material follows from physics:
sample 0 is re-solved with each of the three materials on the problem rebuilt from the file
(revision_pi_dd_fem_qoi.rebuild_fields), and exactly one material must reproduce the stored displacement
(relative L2 difference <= 1e-4; the other two differ by orders of magnitude more). The script then links
<out_dir>/data_<geometry>_<material>.npz to the file and aborts unless every one of the six cases is found
exactly once.

    python -m omar_pfem.revision_pidd_identify --in_dir ~/OMAR_pidd/inputs/npz --out_dir ~/OMAR_pidd/inputs
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

from omar_pfem.revision_pi_dd_fem_qoi import fem_solve, rebuild_fields

MATERIALS = ["neo_hookean", "mooney_rivlin", "arruda_boyce"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--N", type=int, default=21)
    ap.add_argument("--materials", nargs="*", default=MATERIALS, help="testing only")
    ap.add_argument("--geometries", nargs="*", default=["B1", "B2"], help="testing only")
    args = ap.parse_args()
    device = torch.device("cpu")
    found, report = {}, []
    for path in sorted(glob.glob(os.path.join(os.path.expanduser(args.in_dir), "*.npz"))):
        d = np.load(path, allow_pickle=True)
        geometry = "B2" if "inner_edges" in d.files else "B1"
        n_total = len(d["coord"])
        if geometry == "B1":
            from omar_pfem.train_B1 import load_fem_dataset_Q4_with_materials_and_random_force as load_ds
        else:
            from omar_pfem.train_B2 import load_fem_dataset_Q4_with_materials_and_random_force as load_ds
        _, test = load_ds(path, 0, 1)
        s = test[0]
        fields, _ = rebuild_fields(s, geometry, args.N)
        u_st = np.asarray(s["uv_exact"], dtype=np.float64)
        diffs = {}
        for m in args.materials:
            sol, _, _ = fem_solve(geometry, args.N, fields, m, device)
            diffs[m] = float(np.linalg.norm(sol["u"] - u_st) / np.linalg.norm(u_st))
        match = [m for m, v in diffs.items() if v <= 1e-4]
        rec = {"file": path, "geometry": geometry, "n_samples": n_total, "rel_diff_by_material": diffs,
               "material": match[0] if len(match) == 1 else None}
        report.append(rec)
        print(json.dumps(rec))
        if len(match) == 1:
            found.setdefault((geometry, match[0]), []).append(path)
    os.makedirs(os.path.expanduser(args.out_dir), exist_ok=True)
    ok = True
    for g in args.geometries:
        for m in args.materials:
            paths = found.get((g, m), [])
            if len(paths) != 1:
                print(f"ERROR: case {g} x {m}: {len(paths)} matching files")
                ok = False
                continue
            dst = os.path.join(os.path.expanduser(args.out_dir), f"data_{g}_{m}.npz")
            if os.path.lexists(dst):
                os.remove(dst)
            os.symlink(os.path.abspath(paths[0]), dst)
            print(f"{g} x {m}: {paths[0]} -> {dst}")
    with open(os.path.join(os.path.expanduser(args.out_dir), "identify_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    if not ok:
        raise SystemExit("identification incomplete -- nothing should be submitted")
    print("ALL SIX DATASETS IDENTIFIED")


if __name__ == "__main__":
    main()
