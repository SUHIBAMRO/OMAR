"""Scoring of round Z3 (no_zoo3d_preregistration.json) from the compact lines (Z3 ...).

    python -m omar_pfem.verification_agent.no_zoo3d_score <compact_a.txt> <compact_b.txt>
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CLASSES = ("T1_plate_hole_tension", "C2_cube_spherical_cavity", "C3_twisted_cuboid", "C4_hollow_sphere_pressure",
           "C5_grooved_shaft", "C6_L_bracket_bolt")
NEED = 4                    # of 6 classes (no_zoo3d_preregistration.json)
ARCHS = ("deeponet", "deeponet_ff", "transolver_film", "lno", "mgn_t")


def parse(paths):
    R = {}
    for p in paths:
        for line in open(p):
            t = line.split()
            if not t or t[0] != "Z3":
                continue
            cls, arch, seed = t[1], t[2], int(t[3])
            if t[4] == "DIVERGED":
                R[(cls, arch, seed)] = {"L2": np.inf, "H1": np.inf, "energy": np.inf, "stress": np.inf}
                continue
            f = lambda x: float(x) if x != "-" else np.nan
            R[(cls, arch, seed)] = {"L2": f(t[4]), "H1": f(t[5]), "energy": f(t[6]), "stress": f(t[7]),
                                    "nonfinite": f(t[8]), "n_param": int(t[9]), "train_s": float(t[10]),
                                    "infer_s": float(t[11])}
    return R


def score(paths):
    R = parse(paths)
    pre = json.load(open(os.path.join(HERE, "no_zoo3d_preregistration.json")))["hypotheses_and_predictions"]
    mean = {}
    for c in CLASSES:
        for a in ARCHS:
            v = [R[(c, a, s)] for s in (0, 1) if (c, a, s) in R]
            if len(v) == 2:
                mean[(c, a)] = {k: float(np.mean([x[k] for x in v])) for k in ("L2", "H1", "energy", "stress")}
    complete = all((c, a) in mean for c in CLASSES for a in ARCHS)
    out = {"table": {f"{c}|{a}": m for (c, a), m in mean.items()}, "hypotheses": {}}
    best = {c: min(ARCHS, key=lambda a: mean[(c, a)]["L2"]) for c in CLASSES if all((c, a) in mean for a in ARCHS)}
    top2 = {c: sorted(ARCHS, key=lambda a: mean[(c, a)]["L2"])[:2] for c in best}
    v = lambda ok: "INCONCLUSIVE" if not complete else ("TRUE" if ok else "FALSE")
    n14 = sum(best[c] == "transolver_film" for c in best)
    n15 = sum(mean[(c, "transolver_film")]["stress"] <= 0.5 * mean[(c, "deeponet")]["stress"] for c in best)
    ok16 = all(mean[(c, a)]["L2"] <= 2e-2 for c in best for a in ARCHS)
    n17 = sum("mgn_t" in top2[c] for c in best)
    out["hypotheses"] = {"Z14_film_best": {"classes": n14, "best": best, "verdict": v(n14 >= NEED)},
                         "Z15_film_vs_deeponet_stress": {"classes": n15, "verdict": v(n15 >= NEED)},
                         "Z16_all_accurate": {"verdict": v(ok16)},
                         "Z17_mgnt_top2": {"classes": n17, "top2": top2, "verdict": v(n17 >= NEED)}}
    for h, x in out["hypotheses"].items():
        p = pre[h]["prediction"]
        x["prediction"] = p
        x["prediction_confirmed"] = None if x["verdict"] == "INCONCLUSIVE" else (x["verdict"] == ("TRUE" if p else "FALSE"))
    json.dump(out, open(os.path.join(HERE, "no_zoo3d_score.json"), "w"), indent=1, default=float)
    for c in CLASSES:
        print(c, {a: f"{mean[(c, a)]['L2']:.2e}" for a in ARCHS if (c, a) in mean})
    for h, x in out["hypotheses"].items():
        print(h, x["verdict"], x.get("classes", ""))
    return out


if __name__ == "__main__":
    score(sys.argv[1:])
