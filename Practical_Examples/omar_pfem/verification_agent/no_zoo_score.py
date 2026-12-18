"""Scoring of round Z (no_zoo_preregistration.json) from the compact output of the no_zoo jobs."""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("rel_L2", "rel_H1", "energy", "reaction", "reaction_moment", "stress_L2", "local_u", "local_vm", "peak_vm")
CLASSES = ("class_A", "B_nh_cook", "C_nh_l_bracket", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar",
           "G_nh_stepped_plate", "H_nh_beam_hole")
ATTN = ("transolver", "transolver_film", "lno", "gnot")
ROUND_Z_ARCHS = ("deeponet", "deeponet_ff", "transolver", "transolver_film", "lno", "gnot", "mgn")
REF = {"class_A": 16, "B_nh_cook": 32, "C_nh_l_bracket": 32, "D_nh_two_holes": 16, "E_nh_square_hole": 32,
       "F_nh_notched_bar": 32, "G_nh_stepped_plate": 16, "H_nh_beam_hole": 32}


def num(s):
    return float("nan") if s == "nan" else float(s)


def parse(path):
    F, M, T, C, H = {}, {}, {}, {}, {}
    for line in open(path):
        p = line.split()
        if not p:
            continue
        if p[0] == "HPO":
            H[p[1]] = {"best": int(p[3]), "cfg": json.loads(p[4])}
        elif p[0] == "T":
            cls, k = p[2].split("|")
            T[(p[1], cls, int(k))] = {"L2": num(p[3]), "H1": num(p[4]), "n_param": int(p[5])}
        elif p[0] == "F" and "DIVERGED" not in p:
            cls, arch, loss, seed, split = p[1], p[2], p[3], int(p[4]), p[5]
            vals = [tuple(num(x) for x in v.split("/")) for v in p[9:]]
            d = {k: {"mean": v[0], "max": v[1]} for k, v in zip(KEYS, vals)}
            d["point"] = {"mean": vals[len(KEYS)][0], "max": vals[len(KEYS)][1]} if len(vals) > len(KEYS) else None
            d["n_param"], d["train_s"], d["inf_ms"] = int(p[6]), float(p[7]), float(p[8].rstrip("ms"))
            F[(cls, arch, loss, seed, split)] = d
        elif p[0] == "M":
            cls, arch, loss, seed, split, mesh = p[1], p[2], p[3], int(p[4]), p[5], p[6]
            l2, h1 = p[8].split("/"), p[9].split("/")
            M[(cls, arch, loss, seed, split, mesh)] = {"nodes": int(p[7]), "L2": num(l2[0]), "H1": num(h1[0])}
        elif p[0] == "C":
            C[(p[1], int(p[2]), int(p[3]))] = {"L2": num(p[4]), "H1": num(p[5])}
    return F, M, T, C, H


def sm(F, cls, arch, key, loss="l2", split="train", stat="mean"):
    """Seed-averaged statistic (None if a seed is missing)."""
    v = [F[(cls, arch, loss, s, split)][key][stat] for s in (0, 1) if (cls, arch, loss, s, split) in F]
    return float(np.mean(v)) if len(v) == 2 else None


def fem_levels(cls):
    rows = json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse.json")))["rows"]
    out = {}
    for n in (2, 3, 4, 6, 8):
        rr = [r for r in rows if r["n"] == n and not r.get("failed")]
        out[n] = {k: float(np.mean([r[k] for r in rr])) for k in KEYS}
    return out


def matched(fem, key, err):
    for n in (2, 3, 4, 6, 8):
        if fem[n][key] <= err:
            return n
    return ">8"


def score(path):
    F, M, T, C, H = parse(path)
    # round Z is scored on its seven pre-registered architectures only; the round-Z2 runs (CRASHTRAL baselines,
    # model sizes "arch@M") are scored by no_zoo2_score.py
    archs = sorted({k[1] for k in F} & set(ROUND_Z_ARCHS))
    out = {"source": os.path.basename(path), "archs_with_finals": archs,
           "hpo_best": {a: v["cfg"] for a, v in H.items()}}
    # Z1
    z1 = {}
    for cls in ("class_A", "C_nh_l_bracket", "G_nh_stepped_plate"):
        t0, tb = T[("transolver", cls, 0)]["H1"], T[("transolver", cls, H["transolver"]["best"])]["H1"]
        z1[cls] = {"trial0_H1": t0, "winner_H1": tb, "reduction": 1 - tb / t0}
    ok1 = H["transolver"]["best"] != 0 and sum(v["reduction"] >= 0.2 for v in z1.values()) >= 2
    out["Z1_tuning"] = {"winner_trial": H["transolver"]["best"], "per_class": z1, "outcome": "TRUE" if ok1 else "FALSE"}
    # table of seed-averaged mean errors, loss l2, full training set
    tab = {c: {a: {k: sm(F, c, a, k) for k in KEYS} for a in archs} for c in CLASSES}
    out["table_mean_l2"] = tab
    # Z2
    z2 = {}
    for c in CLASSES:
        L = {a: tab[c][a]["rel_L2"] for a in archs if tab[c][a]["rel_L2"] is not None}
        best = min(L.values())
        don = min(L[a] for a in ("deeponet", "deeponet_ff") if a in L)
        z2[c] = {"best_arch": min(L, key=L.get), "best_L2": best, "best_deeponet_L2": don, "within_10pct": don <= 1.1 * best}
    out["Z2_ranking"] = {"per_class": z2, "classes_ok": sum(v["within_10pct"] for v in z2.values()),
                         "outcome": "TRUE" if sum(v["within_10pct"] for v in z2.values()) >= 5 else "FALSE"}
    # Z3
    z3 = {c: tab[c]["transolver_film"]["rel_L2"] < tab[c]["transolver"]["rel_L2"] for c in CLASSES}
    out["Z3_global_conditioning"] = {"film_better": z3, "count": sum(z3.values()),
                                     "outcome": "TRUE" if sum(z3.values()) >= 6 else "FALSE"}
    # Z4
    z4 = {}
    for c in CLASSES:
        r = {}
        for k in ("rel_L2", "rel_H1", "local_vm"):
            att = min(tab[c][a][k] for a in ATTN if tab[c][a][k] is not None and not math.isnan(tab[c][a][k]))
            don = min(tab[c][a][k] for a in ("deeponet", "deeponet_ff") if tab[c][a][k] is not None and not math.isnan(tab[c][a][k]))
            r[k] = att / don
        z4[c] = {"ratio": r, "ok": r["rel_H1"] < r["rel_L2"] and r["local_vm"] < r["rel_L2"]}
    out["Z4_measures"] = {"per_class": z4, "count": sum(v["ok"] for v in z4.values()),
                          "outcome": "TRUE" if sum(v["ok"] for v in z4.values()) >= 6 else "FALSE"}
    # Z5
    def slope(a):
        n = np.array([50, 100, 200, 400], float)
        e = np.array([C[(a, int(x), 0)]["L2"] for x in n])
        return float(np.polyfit(np.log(n), np.log(e), 1)[0])
    s_d, s_t = slope("deeponet"), slope("transolver")
    out["Z5_data_size"] = {"slope_deeponet": s_d, "slope_transolver": s_t,
                           "curve": {f"{a}/{n}": C[(a, n, 0)] for a in ("deeponet", "transolver") for n in (50, 100, 200, 400)},
                           "outcome": "TRUE" if s_t <= s_d - 0.1 else "FALSE"}
    # Z6: deeponet and the best attention-based architecture (lowest geometric-mean L2 of the l2 finals over the
    # 8 classes, fixed before its l2h1 runs: transolver_film); criterion per class as registered
    def z6_arch(a):
        z = {}
        for c in CLASSES:
            s1, s0 = sm(F, c, a, "stress_L2", "l2h1"), tab[c][a]["stress_L2"]
            l1, l0 = sm(F, c, a, "rel_L2", "l2h1"), tab[c][a]["rel_L2"]
            z[c] = {"stress_l2": s0, "stress_l2h1": s1, "L2_l2": l0, "L2_l2h1": l1,
                    "H1_l2": tab[c][a]["rel_H1"], "H1_l2h1": sm(F, c, a, "rel_H1", "l2h1"),
                    "ok": (s1 is not None and s0 is not None and not math.isnan(s0) and s1 <= 0.8 * s0 and l1 <= 1.1 * l0)
                    or (s0 is not None and math.isnan(s0) and s1 is not None and not math.isnan(s1) and l1 <= 1.1 * l0)}
        return z
    att_gm = {a: float(np.exp(np.mean([np.log(tab[c][a]["rel_L2"]) for c in CLASSES])))
              for a in ATTN if a in archs and all(tab[c][a]["rel_L2"] for c in CLASSES)}
    best_att = min(att_gm, key=att_gm.get)
    z6d, z6a = z6_arch("deeponet"), z6_arch(best_att)
    nd, na = sum(v["ok"] for v in z6d.values()), sum(v["ok"] for v in z6a.values())
    att_done = all(v["stress_l2h1"] is not None for v in z6a.values())
    out["Z6_h1_loss"] = {"deeponet": z6d, "deeponet_classes_ok": nd, "best_attention_arch": best_att,
                         "attention_geomean_L2": att_gm, "best_attention": z6a if att_done else None,
                         "best_attention_classes_ok": na if att_done else None,
                         "outcome": ("TRUE" if nd >= 6 and na >= 6 else "FALSE") if att_done else
                         "PENDING (deeponet part " + ("TRUE" if nd >= 6 else "FALSE") + ")"}
    # Z7
    z7 = {}
    for c in CLASSES:
        fem = fem_levels(c)
        L = {a: tab[c][a]["rel_L2"] for a in archs if tab[c][a]["rel_L2"] is not None}
        a = min(L, key=L.get)
        e = tab[c][a]
        mL, mS, mV = matched(fem, "rel_L2", e["rel_L2"]), matched(fem, "stress_L2", e["stress_L2"]), matched(fem, "local_vm", e["local_vm"])
        lev = lambda m: 99 if m == ">8" else m
        fem8 = all(fem[8][k] <= e[k] or math.isnan(e[k]) for k in KEYS)
        z7[c] = {"best_arch": a, "matched_L2": mL, "matched_stress_L2": mS, "matched_local_vm": mV,
                 "stress_not_coarser": lev(mS) <= lev(mL) and lev(mV) <= lev(mL), "fem8_at_least_as_accurate": fem8,
                 "no_errors": e, "fem2": fem[2], "fem8": fem[8]}
    n7 = sum(v["stress_not_coarser"] for v in z7.values())
    out["Z7_matched_fem"] = {"per_class": z7, "stress_matched_coarser_or_equal": n7,
                             "fem8_all": all(v["fem8_at_least_as_accurate"] for v in z7.values()),
                             "outcome": "TRUE" if n7 >= 7 and all(v["fem8_at_least_as_accurate"] for v in z7.values()) else "FALSE"}
    # Z8
    z8 = {}
    for c in CLASSES:
        r = {}
        for a in ("deeponet", "mgn"):
            base = tab[c][a]["rel_L2"]
            for (cc, aa, loss, s, sp, mesh), v in M.items():
                if cc == c and aa == a and loss == "l2" and sp == "train":
                    r.setdefault(f"{a}/{mesh}", []).append(v["L2"])
            for k in [k for k in r if k.startswith(a)]:
                r[k] = {"L2": float(np.mean(r[k])), "change": float(np.mean(r[k])) / base - 1 if base else None}
        fine = {k: v for k, v in r.items() if k.startswith("mgn") and int(k.split("_M")[1]) > REF[c]}
        z8[c] = {"zero_shot": r, "deeponet_ok": all(abs(v["change"]) < 0.05 for k, v in r.items() if k.startswith("deeponet")),
                 "mgn_fine_gt20": any(v["change"] > 0.2 for v in fine.values())}
    n8 = sum(v["mgn_fine_gt20"] for v in z8.values())
    ok8 = all(v["deeponet_ok"] for v in z8.values()) and n8 >= 5
    out["Z8_inference_mesh"] = {"per_class": z8, "deeponet_all_lt5pct": all(v["deeponet_ok"] for v in z8.values()),
                                "mgn_classes_gt20pct": n8, "outcome": "TRUE" if ok8 else "FALSE"}
    # Z9
    z9 = {}
    for c in CLASSES:
        k = (c, "deeponet", "l2", 0, f"train_L{REF[c] // 2}")
        b = F.get((c, "deeponet", "l2", 0, "train"))
        if k in F and b:
            z9[c] = {"L2_ref_data": b["rel_L2"]["mean"], "L2_half_level_data": F[k]["rel_L2"]["mean"],
                     "change": F[k]["rel_L2"]["mean"] / b["rel_L2"]["mean"] - 1}
    n9 = sum(abs(v["change"]) < 0.1 for v in z9.values())
    out["Z9_training_mesh"] = {"per_class": z9, "classes_lt10pct": n9, "outcome": "TRUE" if n9 >= 6 else "FALSE"}
    # exploratory, NOT pre-registered: coarse training data for the other architectures (seed 0, change of the
    # mean test L2 against the reference-level data) and the learning-curve slope of every architecture run on A
    ex = {"note": "exploratory, not pre-registered", "coarse_data": {}, "curve_slope_class_A": {}}
    for a in sorted({k[1] for k in F if k[4] != "train"}):
        r = {}
        for c in CLASSES:
            b = F.get((c, a, "l2", 0, "train"))
            for lv, lab in ((REF[c] // 2, "half"), (REF[c] // 4, "quarter")):
                k = (c, a, "l2", 0, f"train_L{lv}")
                if b and k in F:
                    r[f"{c}/{lab}"] = F[k]["rel_L2"]["mean"] / b["rel_L2"]["mean"] - 1
        h = [v for k, v in r.items() if k.endswith("half")]
        ex["coarse_data"][a] = {"change": r, "half_level_classes_lt10pct": sum(abs(v) < 0.1 for v in h),
                                "half_level_classes": len(h)}
    for a in sorted({k[0] for k in C}):
        if all((a, n, 0) in C for n in (50, 100, 200, 400)):
            ex["curve_slope_class_A"][a] = slope(a)
    out["exploratory"] = ex
    json.dump(out, open(os.path.join(HERE, "no_zoo_score.json"), "w"), indent=1, default=str)
    for k, v in out.items():
        if k.startswith("Z"):
            print(k, v["outcome"])
    return out


if __name__ == "__main__":
    score(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "cluster_jobs", "no_zoo_compact_2026-12-18.txt"))
