"""Scoring of rounds S, R and M2 (fem_iter_preregistration.json, tm_repro_preregistration.json,
knowledge_m2_preregistration.json).

    python -m omar_pfem.verification_agent.round_SRM2_score S <fem_iter compact file>
    python -m omar_pfem.verification_agent.round_SRM2_score R
    python -m omar_pfem.verification_agent.round_SRM2_score M2
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ITER = ("cg_jacobi_gpu", "cg_amg_gpu", "cg_amg_gpu_frozen", "cg_amg_cpu", "gmres_ilu_cpu")


def parse_s(path):
    T = {}
    for line in open(path):
        p = line.split()
        if len(p) >= 6 and p[0] == "S":
            T[(p[1], p[2], int(p[3]))] = {"s": None if p[4] == "-" else float(p[4]),
                                          "diff": None if p[5] == "-" else float(p[5]), "timed": int(p[6]),
                                          "fail": line.count("sample ")}
    return T


def score_s(path):
    T = parse_s(path)
    classes = sorted({k[0] for k in T})
    fastest = {}
    for c in classes:
        for n in sorted({k[2] for k in T if k[0] == c}):
            cand = {k[1]: v["s"] for k, v in T.items() if k[0] == c and k[2] == n and v["s"]}
            if cand:
                fastest[(c, n)] = min(cand, key=cand.get)
    s1 = {f"{c}/{n}": fastest.get((c, n)) for c in classes for n in (4, 8)}
    ok1 = all(v in ("direct_gpu_cudss", "direct_cpu_pardiso") for v in s1.values()) and len(s1) == 2 * len(classes)
    s2 = {}
    for c in classes:
        d = T.get((c, "direct_gpu_cudss", 128), {}).get("s")
        it = [T.get((c, s, 128), {}).get("s") for s in ITER]
        it = [x for x in it if x]
        s2[c] = bool(d and (not it or d < min(it)))
    s3 = {}
    for n in (32, 64, 128):
        cnt = 0
        for c in classes:
            a, b = T.get((c, "cg_amg_gpu_frozen", n), {}).get("s"), T.get((c, "cg_amg_gpu", n), {}).get("s")
            cnt += bool(a and (b is None or a < b))
        s3[n] = cnt
    diffs = [v["diff"] for k, v in T.items() if k[1] in ITER and v["diff"] is not None]
    fr = [v for k, v in T.items() if k[1] == "cg_amg_gpu_frozen"]
    out = {"fastest": {f"{c}/{n}": v for (c, n), v in fastest.items()},
           "S1_small_direct": {"cells": s1, "outcome": "TRUE" if ok1 else "FALSE"},
           "S2_large_direct": {"per_class": s2, "count": sum(s2.values()),
                               "outcome": "TRUE" if sum(s2.values()) >= 6 else "FALSE"},
           "S3_frozen_amg": {"classes_per_level": s3, "outcome": "TRUE" if all(v >= 6 for v in s3.values()) else "FALSE"},
           "S4_reliability": {"max_diff": max(diffs) if diffs else None, "frozen_failed_solves": sum(v["fail"] for v in fr),
                              "frozen_solves": 3 * len(fr),
                              "outcome": "TRUE" if diffs and max(diffs) <= 1e-8 and sum(v["fail"] for v in fr) <= 0.05 * 3 * len(fr)
                              else "FALSE"}}
    json.dump(out, open(os.path.join(HERE, "fem_iter_score.json"), "w"), indent=1)
    return out


def score_r():
    R = json.load(open(os.path.join(HERE, "tm_repro_result.json")))
    gpu = next((v for k, v in R.items() if k != "cpu"), None)
    cpu = R.get("cpu")
    out = {"gpu": gpu and {k: gpu[k] for k in ("gpu", "n_points", "n_inner_dof", "assembly_s", "loop_256_s", "speedup_256",
                                              "problems_per_second_1024")},
           "gpu_1024_s": gpu and gpu["batched"]["1024"]["seconds"], "cpu_per_s": cpu and cpu["problems_per_second_1024"],
           "R1_gpu_throughput": {"outcome": "TRUE" if gpu and gpu["batched"]["1024"]["seconds"] <= 0.1 else "FALSE"},
           "R2_gpu_speedup": {"outcome": "TRUE" if gpu and gpu["speedup_256"] >= 50 else "FALSE"},
           "R3_cpu_throughput": {"outcome": "TRUE" if cpu and cpu["problems_per_second_1024"] >= 1000 else "FALSE"}}
    json.dump(out, open(os.path.join(HERE, "tm_repro_score.json"), "w"), indent=1, default=float)
    return out


def score_m2():
    E = json.load(open(os.path.join(HERE, "knowledge_experiment_m2.json")))
    g, o, f = E["improved_growing"], E["original_growing"], E["improved_frozen"]
    out = {"n_classes": E["n_classes"], "n_decisions": E["n_decisions"], "excluded": E["excluded"],
           "M6_improved_misses": {"value": g["all"]["miss_rate"], "outcome": "TRUE" if g["all"]["miss_rate"] <= 0.25 else "FALSE"},
           "M7_improvement": {"original": o["all"]["miss_rate"], "improved": g["all"]["miss_rate"],
                              "outcome": "TRUE" if o["all"]["miss_rate"] - g["all"]["miss_rate"] >= 0.30 else "FALSE"},
           "M8_growing_vs_frozen": {"growing": g["all"]["miss_rate"], "frozen": f["all"]["miss_rate"],
                                    "outcome": "TRUE" if g["all"]["miss_rate"] <= f["all"]["miss_rate"] else "FALSE"},
           "M9_cost": {"value": g["all"]["mean_regret"],
                       "outcome": "TRUE" if g["all"]["mean_regret"] is not None and g["all"]["mean_regret"] <= 1.6 else "FALSE"},
           "M10_replication": {"value": o["all"]["miss_rate"], "outcome": "TRUE" if o["all"]["miss_rate"] >= 0.5 else "FALSE"},
           "M11_learning": {"first": g["first_half"]["miss_rate"], "second": g["second_half"]["miss_rate"],
                            "outcome": "TRUE" if g["second_half"]["miss_rate"] <= g["first_half"]["miss_rate"] else "FALSE"}}
    json.dump(out, open(os.path.join(HERE, "knowledge_m2_score.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    r = {"S": lambda: score_s(sys.argv[2]), "R": score_r, "M2": score_m2}[sys.argv[1]]()
    for k, v in r.items():
        if isinstance(v, dict) and "outcome" in v:
            print(k, v["outcome"])
