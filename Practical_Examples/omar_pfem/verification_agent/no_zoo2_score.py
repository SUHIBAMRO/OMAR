"""Scoring of round Z2 (no_zoo2_preregistration.json): the CRASHTRAL baselines and the model-size study.

    python -m omar_pfem.verification_agent.no_zoo2_score res_Z.txt [runs_dir]
"""
import json
import math
import os
import sys

import numpy as np

from omar_pfem.verification_agent.no_zoo_score import CLASSES, parse, sm

HERE = os.path.dirname(os.path.abspath(__file__))
NEW = ("transolver_pp", "transolver3", "geotransolver", "mgn_t", "smart")
REF_ARCH = "transolver_film"


def ok_num(v):
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def score(compact, runs=os.path.join(HERE, "no_zoo_runs")):
    from omar_pfem.verification_agent import no_zoo_crashtral as X
    F, M, T, C, H = parse(compact)
    out = {"source": os.path.basename(compact), "hpo_best": {a: H[a]["cfg"] for a in NEW if a in H},
           "table": {c: {a: {k: sm(F, c, a, k) for k in ("rel_L2", "rel_H1", "stress_L2", "local_vm")}
                         for a in NEW + (REF_ARCH,)} for c in CLASSES}}
    tab = out["table"]
    # a hypothesis is scored only when every run it needs is present; otherwise PENDING
    done = {a: all((c, a, "l2", 0, "train") in F and (c, a, "l2", 1, "train") in F for c in CLASSES) for a in NEW}
    out["complete"] = done
    pend = lambda archs: not all(done[a] for a in archs)
    # Z10
    z10 = {}
    for a in NEW:
        better = [c for c in CLASSES if ok_num(tab[c][a]["rel_L2"]) and ok_num(tab[c][REF_ARCH]["rel_L2"])
                  and tab[c][a]["rel_L2"] < 0.9 * tab[c][REF_ARCH]["rel_L2"]]
        z10[a] = {"classes_more_than_10pct_better": better, "count": len(better)}
    out["Z10_no_stronger_baseline"] = {"per_arch": z10, "outcome": "PENDING" if pend(NEW) else
                                       ("TRUE" if all(v["count"] < 5 for v in z10.values()) else "FALSE")}
    # Z11
    b11 = [c for c in CLASSES if ok_num(tab[c]["mgn_t"]["local_vm"]) and ok_num(tab[c][REF_ARCH]["local_vm"])
           and tab[c]["mgn_t"]["local_vm"] < tab[c][REF_ARCH]["local_vm"]]
    out["Z11_local_stress"] = {"classes_mgn_t_better": b11, "count": len(b11),
                               "outcome": "PENDING" if pend(("mgn_t",)) else ("TRUE" if len(b11) >= 5 else "FALSE")}
    # Z12
    z12 = {}
    for size in ("M", "L"):
        better = []
        for c in CLASSES:
            s = F.get((c, REF_ARCH, "l2", 0, "train"))
            v = F.get((c, f"{REF_ARCH}@{size}", "l2", 0, "train"))
            if s and v and v["rel_L2"]["mean"] < s["rel_L2"]["mean"]:
                better.append(c)
        z12[size] = {"classes_better_than_S": better, "count": len(better),
                     "n_classes_run": sum((c, f"{REF_ARCH}@{size}", "l2", 0, "train") in F for c in CLASSES)}
    out["Z12_data_constrained_size"] = {"per_size": z12, "outcome": "TRUE" if z12["M"]["count"] <= 4 and
                                        z12["L"]["count"] <= 3 and all(v["n_classes_run"] == 8 for v in z12.values())
                                        else "FALSE"}
    # Z13 (per-sample results)
    D = X.load_runs(runs)
    inv = {c: {a: float(np.nanmean([r["inverted"] for r in D[c][a]["rows"].values()]))
               for a in D.get(c, {})} for c in CLASSES}
    z13 = {}
    for a in ("geotransolver", "mgn_t"):
        better = [c for c in CLASSES if a in inv[c] and REF_ARCH in inv[c] and inv[c][a] < inv[c][REF_ARCH]]
        z13[a] = {"classes_fewer_inverted": better, "count": len(better)}
    out["Z13_shape_fidelity"] = {"inverted_share": inv, "per_arch": z13,
                                 "outcome": "PENDING" if pend(("geotransolver", "mgn_t")) else
                                 ("TRUE" if max(v["count"] for v in z13.values()) >= 5 else "FALSE")}
    json.dump(out, open(os.path.join(HERE, "no_zoo2_score.json"), "w"), indent=1, default=str)
    for k, v in out.items():
        if k.startswith("Z"):
            print(k, v["outcome"])
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    score(sys.argv[1], *(sys.argv[2:3]))
