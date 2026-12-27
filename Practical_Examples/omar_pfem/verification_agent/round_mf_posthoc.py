"""Round MF, POST HOC analysis (27 Dec 2026, written after mf_score.json was seen; not pre-registered).

The pre-registered score (round_mf score) confirmed only MF3: the 100 level-8 labels alone (L8) beat the k reference
labels of the same cost (Fk) in 6/6 classes, while pre-training on the level-8 labels and fine-tuning on 25 or 50
reference labels (MF25, MF50) lost to the cost-matched reference arms in every class. This script asks why, from the
stored results only:
  1. L8 against the larger reference arms (F25k, F50, F50k) and against MF25 / MF50 (class mean test rel_L2, 2 seeds);
  2. the error of the level-8 labels themselves: level-8 FEM against the reference on the 25 test samples of each class
     (no_runs/<class>/qoi_fem_coarse_exact.json, exact evaluation of round QA; the training draws come from the same
     distribution), compared with the operators' test errors;
  3. the fit to the fine-tuning labels: final training loss (mean of the last 100 steps, relative L2) of each stage
     against the test error.

    python -m omar_pfem.verification_agent.round_mf_posthoc   -> mf_posthoc.json
"""
import json
import os
import sys

import numpy as np

from omar_pfem.verification_agent import round_mf as M

HERE = M.HERE


def main():
    score = os.path.join(HERE, "mf_score.json")
    if not os.path.exists(score):
        sys.exit("STOP: mf_score.json missing (run round_mf score first)")
    T = M.table()                                        # raises if a run is missing
    cnt = lambda a, b, m="rel_L2": [c for c in M.CLASSES if T[(c, a)][m] < T[(c, b)][m]]
    comp = {f"{a}<{b}": cnt(a, b) for a, b in (("L8", "Fk"), ("L8", "F25"), ("L8", "F25k"), ("L8", "F50"),
                                               ("L8", "F50k"), ("L8", "MF25"), ("L8", "MF50"), ("MF25", "F25"),
                                               ("MF50", "F50"))}
    comp_stress = {f"{a}<{b}": cnt(a, b, "stress_L2") for a, b in (("L8", "Fk"), ("L8", "F50k"), ("L8", "MF25"))}
    label, fit = {}, {}
    for c in M.CLASSES:
        R = [r for r in json.load(open(os.path.join(HERE, "no_runs", c, "qoi_fem_coarse_exact.json")))["rows"]
             if r["n"] == 8 and not r.get("failed")]
        if len(R) < 20:
            sys.exit(f"STOP: {c}: only {len(R)} level-8 rows")
        label[c] = {"n": len(R), "rel_L2_mean": float(np.mean([r["rel_L2"] for r in R])),
                    "stress_L2_mean": float(np.mean([r["stress_L2"] for r in R]))}
        for cfg in ("MF25", "MF50", "F25", "F50", "L8"):
            runs = [json.load(open(os.path.join(M.OUT, c, f"{cfg}_seed{s}.json"))) for s in M.SEEDS]
            fit[f"{c}|{cfg}"] = {"final_train_loss_by_stage": [float(np.mean([r["stages"][j]["final_loss_mean_last100"]
                                                                               for r in runs]))
                                                               for j in range(len(runs[0]["stages"]))],
                                 "test_rel_L2": T[(c, cfg)]["rel_L2"]}
    ratio = {c: {"operator_L8_over_label_rel_L2": T[(c, "L8")]["rel_L2"] / label[c]["rel_L2_mean"],
                 "operator_L8_over_label_stress_L2": T[(c, "L8")]["stress_L2"] / label[c]["stress_L2_mean"]}
             for c in M.CLASSES}
    out = {"post_hoc": True, "written_after": "mf_score.json", "counts_rel_L2": {k: len(v) for k, v in comp.items()},
           "classes_rel_L2": comp, "counts_stress_L2": {k: len(v) for k, v in comp_stress.items()},
           "level8_label_error": label, "operator_over_label_error": ratio, "fit": fit,
           "k": {c: M.k_of(c)[0] for c in M.CLASSES}}
    json.dump(out, open(os.path.join(HERE, "mf_posthoc.json"), "w"), indent=1)
    print("POST HOC MF:", ", ".join(f"{k} {v}/6" for k, v in out["counts_rel_L2"].items()))
    print("level-8 label error rel_L2 (%):", {c[0]: round(100 * v["rel_L2_mean"], 3) for c, v in label.items()})
    print("L8 operator / label error (rel_L2):",
          {c[0]: round(v["operator_L8_over_label_rel_L2"], 1) for c, v in ratio.items()})
    return out


if __name__ == "__main__":
    main()
