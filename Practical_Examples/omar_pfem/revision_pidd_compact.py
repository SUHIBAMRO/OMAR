"""Compact, paste-able summary of the revision_pidd job (all finished cases under --root).

Per case: device, sanity-check verdict, DD selection errors of both recipes, mean errors (%) of FEM(N=21), PI and
both DD recipes against the N=201 reference, and the pre-registered paired Wilcoxon comparison PI vs. the selected
DD recipe (p < 0.05).

    python -m omar_pfem.revision_pidd_compact --root /scratch/gole3157/pfem_run/revision_2026_12/pidd
"""
import argparse
import glob
import json
import os

import numpy as np


def wilcoxon_p(a, b):
    from scipy.stats import wilcoxon
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(a, b).pvalue)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    for path in sorted(glob.glob(os.path.join(args.root, "*", "qoi_*.json"))):
        d = json.load(open(path))
        case = f"{d['geometry']}_{d['material']}"
        cdir = os.path.dirname(path)
        sel = {}
        for r in ("adam", "adamw"):
            j = os.path.join(cdir, f"dd_{r}", f"data_driven_{case}.json")
            if os.path.exists(j):
                jj = json.load(open(j))
                sel[r] = (jj["best_val_rel_L2"], jj["best_step"], jj["train_wall_clock_s"])
        chosen = min(sel, key=lambda r: sel[r][0]) if sel else None
        v = d["verdict"]
        print(f"## {case} | {d['device']} | n={d['ntest']} | fine_N={d['fine_N']} | wall {d['wall_s']:.0f} s")
        print(f"   S1 {v['S1_pass']} ({v['S1_max']:.1e}) S2 {v['S2_pass']} "
              f"({'-' if not v['S2'] else '%.1e' % v['S2']['rel_diff']}) S3 {v['S3_pass']} "
              f"S4 {v['S4_pass']} ({v['S4_max']:.1e})")
        print("   DD selection (val relL2, step, train s): "
              + "; ".join(f"{r} {a:.4f} @{b} {c:.0f}s" for r, (a, b, c) in sel.items()) + f" -> {chosen}")
        m = d["vs_fine_reference"]
        cols = [k for k in ["FEM", "PI", "DD_adam", "DD_adamw"] if k in m]
        print("   " + f"{'QoI':<34}" + "".join(f"{c:>10}" for c in cols) + f"{'PI vs DD*':>16}")
        for q in m["FEM"]:
            ps = [r["PI"][q] for r in d["per_sample"]]
            line = "   " + f"{q:<34}" + "".join(f"{m[c][q]['mean'] * 100:>9.2f}%" for c in cols)
            if chosen and f"DD_{chosen}" in d["per_sample"][0]:
                ds = [r[f"DD_{chosen}"][q] for r in d["per_sample"]]
                p = wilcoxon_p(ps, ds)
                tag = "n.s." if p >= 0.05 else ("PI" if np.mean(ps) < np.mean(ds) else "DD")
                line += f"{tag:>8} p={p:.1e}"
            print(line)
        sm = d["same_mesh_vs_stored_N21"]
        print("   same-mesh vs stored N=21 (H1 %): " + "  ".join(
            f"{k} {sm[k]['H1_semi_rel']['mean'] * 100:.2f}" for k in sm))
        s3 = d["checks"]["S3"]
        if s3:
            print("   S3 H1 N=101 vs 201 / FEM21 vs 201: " + "  ".join(
                f"{c['H1_check_N_vs_fine'] * 100:.2f}/{c['H1_FEM_N_vs_fine'] * 100:.2f}" for c in s3))


if __name__ == "__main__":
    main()
