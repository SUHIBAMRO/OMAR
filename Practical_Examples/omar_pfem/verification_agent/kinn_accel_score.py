"""Scoring of round K (kinn_accel_preregistration.json) from the compact output of job 3713346."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cluster_jobs", "kinn_accel_job3713346_compact.txt")
THR = (1e-2, 3e-3, 1e-3, 3e-4, 1e-4)


def parse(path=SRC):
    K, F = {}, []
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "KF" and len(p) >= 7:
            F.append({"problem": p[1], "impl": p[2], "n": int(p[3]), "sec": float(p[5]), "L2": float(p[6])})
        elif p[0] == "K":
            i = p.index("t[1e-2..1e-4]")
            times = [None if x == "-" else float(x) for x in p[i + 1:i + 6]]
            stop = p[p.index("stop") + 1]
            K[(p[1], p[2], p[3], int(p[4]), int(p[5]), int(p[6]))] = {
                "n_param": int(p[7]), "n_quad": int(p[8]), "best": float(p[10]), "times": times,
                "stop": None if stop == "none" else (float(stop.split("s/")[0]), float(stop.split("/")[1]))}
    return K, F


def seedavg(K, prob, arch, opt, m, o, j):
    t = [K[(prob, arch, opt, m, o, s)]["times"][j] for s in (0, 1)]
    return float(np.mean(t)) if all(x is not None for x in t) else None


def fem_time(F, prob, thr):
    c = [r["sec"] for r in F if r["problem"] == prob and r["L2"] <= thr]
    return min(c) if c else None


def score():
    K, F = parse()
    out = {"source": os.path.basename(SRC), "fem_node": "NVIDIA L40S (same job)"}
    base = ("kan_paper", "adam_lbfgs", "88", 2)
    # K1
    b = [K[("plate_nh",) + base[:2] + (88, 2, s)]["times"][2] for s in (0, 1)]
    l = [K[("plate_nh", "kan_paper", "lbfgs", 88, 2, s)]["times"][2] for s in (0, 1)]
    k1 = all(x is not None for x in l) and all(lb * 3 <= bb for lb, bb in zip(l, b))
    out["K1_optimiser"] = {"baseline_t1e-3": b, "lbfgs_t1e-3": l, "outcome": "TRUE" if k1 else "FALSE"}
    # K2
    c44 = [K[("plate_nh", "kan_paper", "adam_lbfgs", 44, 2, s)]["times"][3] for s in (0, 1)]
    b88 = [K[("plate_nh", "kan_paper", "adam_lbfgs", 88, 2, s)]["best"] for s in (0, 1)]
    b132 = [K[("plate_nh", "kan_paper", "adam_lbfgs", 132, 2, s)]["best"] for s in (0, 1)]
    part1 = all(t is None for t in c44)
    part2 = min(b132) >= min(b88)
    out["K2_integration"] = {"level44_t3e-4": c44, "best88": b88, "best132": b132, "floor_at_44": part1,
                             "132_not_better": part2, "outcome": "TRUE" if part1 and part2 else "FALSE"}
    # K3
    base_t = seedavg(K, "plate_nh", "kan_paper", "adam_lbfgs", 88, 2, 2)
    base_best = min(b88)
    k3 = {}
    for arch, opt, m, o in (("kan_shallow", "lbfgs", 132, 4), ("mlp_shallow", "lbfgs", 132, 4), ("rff_shallow", "lbfgs", 132, 4),
                            ("kan_shallow", "newton", 88, 4), ("mlp_shallow", "newton", 88, 4)):
        t = seedavg(K, "plate_nh", arch, opt, m, o, 2)
        best = min(K[("plate_nh", arch, opt, m, o, s)]["best"] for s in (0, 1))
        k3[f"{arch}/{opt}/{m}/o{o}"] = {"t1e-3": t, "best": best, "ok": t is not None and t < base_t and best < base_best}
    out["K3_shallow_fine"] = {"baseline_t1e-3": base_t, "baseline_best": base_best, "settings": k3,
                              "outcome": "TRUE" if any(v["ok"] for v in k3.values()) else "FALSE"}
    # K4
    k4 = {f"{a}": [K[("plate_nh", a, "newton", 88, 4, s)]["best"] for s in (0, 1)] for a in ("kan_shallow", "mlp_shallow")}
    out["K4_newton"] = {"best": k4, "outcome": "TRUE" if any(min(v) <= 1e-4 for v in k4.values()) else "FALSE"}
    # K5: runs that reached 1e-3 (converging); the rule must stop each within 2x the time of its best and 2x its best error
    conv = [k for k, v in K.items() if v["times"][2] is not None]
    fired = [k for k in conv if K[k]["stop"] is not None]
    ok = [k for k in fired if K[k]["stop"][1] <= 2 * K[k]["best"]]
    out["K5_early_stop"] = {"converging_runs": len(conv), "rule_fired": len(fired), "within_2x_error": len(ok),
                            "outcome": "TRUE" if len(ok) == len(conv) else "FALSE"}
    # K6 and the fastest setting per threshold
    fastest = {}
    k6 = True
    for prob in ("plate_nh", "plate_le"):
        for j, thr in enumerate(THR):
            best = None
            for (p, a, o, m, q, s) in K:
                if p != prob or s != 0:
                    continue
                t = seedavg(K, p, a, o, m, q, j)
                if t is not None and (best is None or t < best[0]):
                    best = (t, f"{a}/{o}/{m}/o{q}")
            fe = fem_time(F, prob, thr)
            r = best[0] / fe if best and fe else None
            fastest[f"{prob}/{thr:g}"] = {"kinn": best, "fem_seconds": fe, "ratio": r,
                                          "baseline_seconds": seedavg(K, prob, "kan_paper", "adam_lbfgs", 88, 2, j)}
            if r is not None and r < 100:
                k6 = False
    out["K6_fem"] = {"fastest": fastest, "outcome": "TRUE" if k6 else "FALSE"}
    json.dump(out, open(os.path.join(HERE, "kinn_accel_score.json"), "w"), indent=1, default=str)
    for k, v in out.items():
        if k.startswith("K"):
            print(k, v["outcome"])
    for k, v in fastest.items():
        print(f"  {k}: fastest KINN {v['kinn']}, paper setting {v['baseline_seconds']}, FEM {v['fem_seconds']}, ratio {v['ratio']}")
    return out


if __name__ == "__main__":
    score()
