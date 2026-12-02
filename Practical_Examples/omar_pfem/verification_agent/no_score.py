"""Score the neural-operator assessment of class A against the frozen predictions N1-N5
(no_assessment_preregistration.json).

Inputs: the compact cluster result (cluster_jobs/no_class_A_result.json: training, test errors,
inference times, torch-fem on the GPU at coarse levels) and the CPU files of this repository
(no_runs/class_A: reference data with generation times, FEM at coarse levels on the CPU).

Matched accuracy: for an architecture with mean test error e, the matched FEM level is the
coarsest level whose mean error over the same test samples is at or below e.
Break-even: N* = (generation + training) / (t_FEM_matched - t_NO), with generation = the CPU
time of the 400 training reference solves and t_NO the GPU inference time per sample.

    python -m omar_pfem.verification_agent.no_score
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "no_runs", "class_A")


def matched(fem_rows, err):
    by = {}
    for r in fem_rows:
        if "failed" not in r:
            by.setdefault(r["n"], []).append(r)
    for n in sorted(by):
        if np.mean([r["rel_L2"] for r in by[n]]) <= err:
            return n, float(np.mean([r["seconds"] for r in by[n]])), float(np.mean([r["rel_L2"] for r in by[n]]))
    return None, None, None


def score(result=None):
    from omar_pfem.verification_agent import no_data as D
    pre = json.load(open(os.path.join(HERE, "no_assessment_preregistration.json")))
    R = json.load(open(result or os.path.join(HERE, "cluster_jobs", "no_class_A_result.json")))
    gen = float(np.sum(np.load(os.path.join(OUT, "train.npz"))["seconds"]))
    cpu = json.load(open(os.path.join(OUT, "fem_coarse_cpu.json")))["rows"]
    gpu_all = R.get("fem_gpu") or []
    gpu = [r for r in gpu_all if r.get("impl", "torchfem_direct") == "torchfem_direct"]   # pre-registered
    tm = [r for r in gpu_all if r.get("impl") == "tensormesh_newton_scipy_lu"]           # supplementary
    arch = {}
    for r in R["runs"]:
        a = arch.setdefault(r["arch"], {"seeds": []})
        a["seeds"].append(r)
    out = {"preregistration_frozen": pre["frozen_utc"], "gpu": R.get("gpu"),
           "generation_seconds_cpu_400": gen, "architectures": {}}
    for name, a in arch.items():
        best = min(a["seeds"], key=lambda r: r["mean_rel_L2"])
        e = best["mean_rel_L2"]
        ent = {"mean_rel_L2_per_seed": [r["mean_rel_L2"] for r in a["seeds"]],
               "best_seed": best["seed"], "mean_rel_L2": e,
               "qoi_mean_rel": {q: float(np.mean(best[q])) for q in ("u_right", "v_hole_top")},
               "train_seconds": best["train_seconds"], "inference_seconds": best["inference_model_seconds_mean"],
               "inference_total_seconds": best["inference_total_seconds_mean"]}
        for dev, rows in (("cpu", cpu), ("gpu", gpu), ("tensormesh_supplementary", tm)):
            n, t, ef = matched(rows, e)
            ent[f"fem_matched_{dev}"] = {"level": n, "seconds": t, "mean_rel_L2": ef}
            if t is not None:
                gain = t - ent["inference_total_seconds"]
                ent[f"break_even_{dev}"] = ((gen + best["train_seconds"]) / gain) if gain > 0 else math.inf
        out["architectures"][name] = ent
    A = out["architectures"]
    bestname = min(A, key=lambda k: A[k]["mean_rel_L2"])
    out["best"] = bestname
    P = {}
    P["N1"] = A[bestname]["mean_rel_L2"] <= 1e-2
    P["N2"] = all(A[k]["mean_rel_L2"] > 1e-3 for k in A)
    P["N3"] = bestname == "transolver"
    m = A[bestname]["fem_matched_cpu"]
    P["N4"] = m["level"] is not None and m["level"] <= 4 and m["seconds"] <= 0.2
    be = [A[bestname].get(f"break_even_{d}") for d in ("cpu", "gpu")]
    be = [b for b in be if b is not None]
    P["N5"] = bool(be) and min(be) >= 1e4
    out["predictions"] = P
    json.dump(out, open(os.path.join(HERE, "no_assessment_score.json"), "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
    return out


if __name__ == "__main__":
    score()
