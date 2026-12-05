"""Scoring of the neural-operator runs on the platform classes (3 Dec 2026) from the compact summary
printed on the cluster (the result files stay on the cluster; their md5 is in the summary).

    python -m omar_pfem.verification_agent.no_platform_score parse <pasted.txt>   # -> cluster_jobs/no_platform_<classes>_summary.json
    python -m omar_pfem.verification_agent.no_platform_score score BC             # -> no_platform_BC_score.json
"""
import ast
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "no_runs")


def parse(path):
    out, cur = {}, None
    for line in open(path):
        w = line.split()
        if not w:
            continue
        if w[0] == "===":
            cur = out[w[1]] = {"class": w[1], "result_md5": w[2], "gpu": " ".join(w[3:]), "runs": [], "fem_gpu_by_level": []}
        elif w[0] == "RUN":
            q = ast.literal_eval(line[line.index("{"):].strip())
            cur["runs"].append({"arch": w[1], "seed": int(w[2]), "n_param": int(w[3]), "train_seconds": float(w[4]),
                                "mean_rel_L2": float(w[5]), "median_rel_L2": float(w[6]),
                                "inference_model_seconds_mean": float(w[7]),
                                "inference_total_seconds_mean": float(w[8]), "qoi_mean_rel": q})
        elif w[0] == "FEM":
            r = {"impl": w[1], "n": int(w[2]), "n_ok": int(w[3]), "n_total": int(w[4])}
            if w[5] != "-":
                r.update(mean_rel_L2=float(w[5]), mean_seconds=float(w[6]))
            cur["fem_gpu_by_level"].append(r)
    return out


def _levels_cpu(cls):
    rows = json.load(open(os.path.join(RUNS, cls, "fem_coarse_cpu.json")))["rows"]
    return {n: (float(np.mean([r["rel_L2"] for r in rows if r["n"] == n and "rel_L2" in r])),
                float(np.mean([r["seconds"] for r in rows if r["n"] == n and "seconds" in r])))
            for n in sorted({r["n"] for r in rows})}


def score_class(S):
    cls = S["class"]
    z = np.load(os.path.join(RUNS, cls, "train.npz"))
    gen = float(z["seconds"].sum())
    fem = {"cpu (scikit-fem + PARDISO)": _levels_cpu(cls)}
    for im in sorted({r["impl"] for r in S["fem_gpu_by_level"]}):
        lv = {r["n"]: (r["mean_rel_L2"], r["mean_seconds"]) for r in S["fem_gpu_by_level"]
              if r["impl"] == im and "mean_rel_L2" in r}
        fem[im] = lv if lv else "failed on every sample"
    by = {}
    for r in S["runs"]:
        by.setdefault(r["arch"], []).append(r)
    arch = {}
    for name, runs in by.items():
        best = min(runs, key=lambda r: r["mean_rel_L2"])
        e = best["mean_rel_L2"]
        ent = {"mean_rel_L2_per_seed": [r["mean_rel_L2"] for r in runs], "best_seed": best["seed"], "mean_rel_L2": e,
               "qoi_mean_rel": best["qoi_mean_rel"], "train_seconds": best["train_seconds"],
               "inference_total_seconds": best["inference_total_seconds_mean"], "matched": {}}
        for dev, lv in fem.items():
            if not isinstance(lv, dict):
                continue
            m = next(((n, t, ef) for n, (ef, t) in sorted(lv.items()) if ef <= e), (None, None, None))
            d = {"level": m[0], "seconds": m[1], "mean_rel_L2": m[2]}
            if m[1] is not None:
                gain = m[1] - ent["inference_total_seconds"]
                d["break_even_queries"] = (gen + best["train_seconds"]) / gain if gain > 0 else math.inf
            ent["matched"][dev] = d
        arch[name] = ent
    return {"class": cls, "result_md5": S["result_md5"], "gpu": S["gpu"], "generation_cpu_seconds_train": gen,
            "fem_by_level": fem, "architectures": arch}


def score(tag):
    pre = json.load(open(os.path.join(HERE, f"no_platform_{tag}_preregistration.json")))
    S = json.load(open(os.path.join(HERE, "cluster_jobs", f"no_platform_{tag}_summary.json")))
    cl = {c: score_class(s) for c, s in S.items()}
    out = {"preregistration_frozen": pre["frozen_utc"], "classes": cl}
    best = {c: min(v["architectures"].items(), key=lambda kv: kv[1]["mean_rel_L2"]) for c, v in cl.items()
            if v["architectures"]}
    if tag == "BC":
        cpu = "cpu (scikit-fem + PARDISO)"
        out["P1"] = {"best": {c: [b[0], b[1]["mean_rel_L2"]] for c, b in best.items()},
                     "confirmed": all(b[1]["mean_rel_L2"] <= 3e-2 for b in best.values())}
        out["P2"] = {"matched_cpu_level_of_best": {c: b[1]["matched"][cpu]["level"] for c, b in best.items()},
                     "confirmed": all((b[1]["matched"][cpu]["level"] or 99) <= 4 for b in best.values())}
        out["P3"] = {"best_arch": {c: b[0] for c, b in best.items()},
                     "confirmed": all(b[0] == "transolver" for b in best.values())}
        B, C = cl["B_nh_cook"]["architectures"], cl["C_nh_l_bracket"]["architectures"]
        out["P4"] = {"B_vs_C": {a: [B[a]["mean_rel_L2"], C[a]["mean_rel_L2"]] for a in B},
                     "confirmed": all(C[a]["mean_rel_L2"] > B[a]["mean_rel_L2"] for a in B)}
        out["note"] = ("torch-fem (the pre-registered GPU FEM) failed on every sample of both classes; the GPU "
                       "comparison uses TensorMesh (Newton + cuDSS and + SciPy LU), which was pre-registered as "
                       "an additional implementation")
    if tag == "D":
        b = best["D_nh_two_holes"]
        lv = b[1]["matched"]["cpu (scikit-fem + PARDISO)"]["level"]
        out["D1"] = {"best": [b[0], b[1]["mean_rel_L2"]], "confirmed": b[1]["mean_rel_L2"] <= 3e-2}
        out["D2"] = {"matched_cpu_level": lv, "confirmed": lv is None or lv > 4}
        out["D3"] = {"best_arch": b[0], "confirmed": b[0] == "deeponet"}
    if tag == "EF":                     # 4 Dec: classes E and F; torch-fem (corrected) on B-F
        cpu = "cpu (scikit-fem + PARDISO)"
        ef = {c: b for c, b in best.items() if c[0] in "EF"}
        out["EF1"] = {"best": {c: [b[0], b[1]["mean_rel_L2"]] for c, b in ef.items()},
                      "confirmed": all(b[1]["mean_rel_L2"] <= 3e-2 for b in ef.values())}
        out["EF2"] = {"best_arch": {c: b[0] for c, b in ef.items()},
                      "confirmed": all(b[0] == "deeponet" for b in ef.values())}
        out["EF3"] = {"matched_cpu_level_of_best": {c: b[1]["matched"][cpu]["level"] for c, b in ef.items()},
                      "confirmed": all((b[1]["matched"][cpu]["level"] or 99) <= 4 for b in ef.values())}
        E, F = cl["E_nh_square_hole"]["architectures"], cl["F_nh_notched_bar"]["architectures"]
        out["EF4"] = {"E_vs_F": {a: [E[a]["mean_rel_L2"], F[a]["mean_rel_L2"]] for a in E},
                      "confirmed": all(F[a]["mean_rel_L2"] > E[a]["mean_rel_L2"] for a in E)}
        rows, ok = [], True
        for c, s_ in S.items():
            tf = {r["n"]: r for r in s_["fem_gpu_by_level"] if r["impl"] == "torchfem_direct"}
            for n, (e_cpu, _) in sorted(cl[c]["fem_by_level"][cpu].items()):
                r = tf.get(n, {})
                good = r.get("n_ok") == r.get("n_total") == 25 and "mean_rel_L2" in r and \
                    abs(r["mean_rel_L2"] - e_cpu) <= max(0.1 * e_cpu, 2e-4)
                ok &= good
                rows.append({"class": c, "level": n, "torchfem": r.get("mean_rel_L2"), "cpu": e_cpu,
                             "solved": f"{r.get('n_ok')}/{r.get('n_total')}", "ok": good})
        out["EF5"] = {"rows": rows, "max_rel_diff": max(abs(r["torchfem"] - r["cpu"]) / r["cpu"] for r in rows
                                                        if r["torchfem"] is not None), "confirmed": ok}
        out["note"] = ("GPU of this run: NVIDIA A100 80GB PCIe (classes A-D: L40S); GPU timings are not "
                       "comparable across the two runs")
    if tag == "GH":                     # 5 Dec: classes G and H
        out["GH1"] = {"best": {c: [b[0], b[1]["mean_rel_L2"]] for c, b in best.items()},
                      "confirmed": all(b[1]["mean_rel_L2"] <= 3e-2 for b in best.values())}
        out["GH2"] = {"best_arch": {c: b[0] for c, b in best.items()},
                      "confirmed": all(b[0] == "deeponet" for b in best.values())}
        tf = [r for s_ in S.values() for r in s_["fem_gpu_by_level"] if r["impl"] == "torchfem_direct"]
        out["GH3"] = {"solved": [f"{r['n']}: {r['n_ok']}/{r['n_total']}" for r in tf],
                      "confirmed": bool(tf) and all(r["n_ok"] == r["n_total"] == 25 for r in tf)}
    path = os.path.join(HERE, f"no_platform_{tag}_score.json")
    json.dump(out, open(path, "w"), indent=1, default=float)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "parse":
        S = parse(sys.argv[2])
        tag = sys.argv[3]
        json.dump(S, open(os.path.join(HERE, "cluster_jobs", f"no_platform_{tag}_summary.json"), "w"), indent=1)
        print({c: len(s["runs"]) for c, s in S.items()})
    else:
        print(json.dumps(score(sys.argv[2]), indent=1, default=float))
