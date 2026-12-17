"""Scoring of round F (fem_fast_preregistration.json) from the compact output of job 3713757 (fem_fast v2)."""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cluster_jobs", "fem_fast_v2_job3713757_compact.txt")


def parse(path=SRC):
    R = {}
    for line in open(path):
        p = line.split()
        if not p or p[0] != "B":
            continue
        cls, impl, n, b = p[1], p[2], int(p[3]), int(p[4])
        sec = float(p[5]) if p[5] != "-" else None
        diff = float(p[6]) if p[6] != "-" else None
        R[(cls, impl, n, b)] = {"sec": sec, "diff": diff, "text": line.strip()}
    return R


def old_fastest(cls, level):
    """Fastest FEM of the runs of 2-5 Dec at a level (seconds per sample), and which."""
    if cls == "A_nh_plate_hole":
        A = json.load(open(os.path.join(HERE, "no_assessment_score.json")))
        best = None
        for a in A["architectures"].values():
            for k in ("fem_matched_cpu", "fem_matched_gpu", "fem_matched_tensormesh_supplementary"):
                m = a.get(k)
                if m and m["level"] == level and (best is None or m["seconds"] < best[0]):
                    best = (m["seconds"], k)
        return best
    for tag in ("BC", "D", "EF", "GH"):
        f = os.path.join(HERE, f"no_platform_{tag}_score.json")
        S = json.load(open(f))
        if cls in S["classes"]:
            fb = S["classes"][cls]["fem_by_level"]
            c = [(v[str(level)][1], impl) for impl, v in fb.items() if str(level) in v]
            return min(c) if c else None
    return None


def score():
    from omar_pfem.verification_agent import method_choice as MC
    R = parse()
    classes = sorted({k[0] for k in R})
    levels = (2, 3, 4, 6, 8)
    fast = [k for k in R if k[1].startswith("fast_p2")]
    out = {"source": os.path.basename(SRC), "gpu_node": "cluster node of job 3713757 (L40S/A100 not printed by fem_fast)"}
    diffs = [R[k]["diff"] for k in fast]
    out["F1_correct"] = {"max_rel_diff": max(diffs), "outcome": "TRUE" if max(diffs) < 1e-6 else "FALSE"}
    ratio = {f"{c}/{n}": R[(c, "skfem_pardiso_cpu", n, 1)]["sec"] / R[(c, "fast_p2_cpu", n, 1)]["sec"] for c in classes for n in levels}
    out["F2_cpu"] = {"min_speedup": min(ratio.values()), "max_speedup": max(ratio.values()),
                     "outcome": "TRUE" if min(ratio.values()) >= 2 else "FALSE"}
    f3 = {f"{c}/{n}": R[(c, "fast_p2_cudss", n, 1)]["sec"] < min(R[(c, "torchfem_direct", n, 1)]["sec"], R[(c, "tensormesh_newton_cudss", n, 1)]["sec"])
          for c in classes for n in levels}
    out["F3_gpu_single"] = {"cells_true": sum(f3.values()), "cells": len(f3), "outcome": "TRUE" if all(f3.values()) else "FALSE"}
    f4 = {f"{c}/{n}": R[(c, "fast_p2_cudss", n, 1)]["sec"] / R[(c, "fast_p2_cudss", n, 25)]["sec"] for c in classes for n in (2, 3, 4)}
    out["F4_batch"] = {"speedup_batch25_vs_1": {k: round(v, 2) for k, v in f4.items()}, "min": min(f4.values()), "max": max(f4.values()),
                       "outcome": "TRUE" if min(f4.values()) >= 5 else "FALSE"}
    f5 = {}
    for c in classes:
        cand = {f"{k[1]}/b{k[3]}": R[k]["sec"] for k in R if k[0] == c and k[2] == 8}
        f5[c] = min(cand, key=cand.get)
    out["F5_fastest"] = {"fastest_at_level_8": f5, "outcome": "TRUE" if all(v == "fast_p2_cudss/b25" for v in f5.values()) else "FALSE"}
    # F6: break-even of the most accurate operator of 3-5 Dec, old fastest FEM vs new fastest FEM at its matched level
    ev = MC.evidence()
    rows = {}
    for c in ev:
        cd = "class_A" if c == "A_nh_plate_hole" else c
        arch = min(ev[c]["arch"], key=lambda a: ev[c]["arch"][a]["err"])
        act = MC.actual(c, ev, arch)
        n = act["matched_level"]
        old = old_fastest(c, n)
        new_c = {f"{k[1]}/b{k[3]}": R[k]["sec"] for k in R if k[0] == cd and k[2] == n and k[1].startswith("fast_p2")}
        new = min(new_c.items(), key=lambda x: x[1])
        v = ev[c]["arch"][arch]
        fixed = ev[c]["generation_seconds"] + v["train"]
        be = lambda t: fixed / (t - v["inf"]) if t > v["inf"] else math.inf
        rows[c] = {"arch": arch, "matched_level": n, "old_fastest": old, "new_fastest": new,
                   "break_even_old": be(old[0]), "break_even_new": be(new[1]),
                   "growth": be(new[1]) / be(old[0])}
    g = [r["growth"] for r in rows.values()]
    out["F6_breakeven"] = {"rows": rows, "classes_growth_ge_3": int(sum(x >= 3 for x in g)), "n_classes": len(g),
                           "outcome": "TRUE" if sum(x >= 3 for x in g) >= 6 else "FALSE"}
    out["note"] = ("fast_p2_cudss converged with 1 load step everywhere except class C at levels 4-8 (2 load steps after the "
                   "registered fallback); the phase times show cuDSS analysis about half of the batch-1 time")
    json.dump(out, open(os.path.join(HERE, "fem_fast_score.json"), "w"), indent=1, default=str)
    for k, v in out.items():
        if k.startswith("F"):
            print(k, v["outcome"], {kk: vv for kk, vv in v.items() if kk not in ("rows", "speedup_batch25_vs_1", "outcome")})
    for c, r in rows.items():
        print(f"  {c}: {r['arch']} level {r['matched_level']} old {r['old_fastest']} -> new {r['new_fastest']}, "
              f"break-even {r['break_even_old']:.0f} -> {r['break_even_new']:.0f} (x{r['growth']:.1f})")
    return out


if __name__ == "__main__":
    score()
