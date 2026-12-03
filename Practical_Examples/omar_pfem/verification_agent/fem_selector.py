"""Automatic choice of the FEM implementation and linear solver by problem size (3 Dec 2026; reply of
30 Nov, step 1: "eventually select the most accurate and efficient approach automatically").

The evidence is the measured solve times of the GPU FEM assessment (cluster job of 30 Nov, A100):
all implementations give the same accuracy on the same mesh (errors within 1.4% at every level), so
the choice is a pure cost decision. For each material class (linear, neo-Hookean) and implementation,
the time is interpolated in log(time) against log(unknowns) between the measured sizes and
extrapolated with the slope of the last two measurements. The choice is the implementation with the
smallest predicted time among those available (GPU present or not).

Validation (leave one size out): every measured size is predicted from the other sizes only, and
the chosen implementation's measured time is compared with the fastest measured one.

    python -m omar_pfem.verification_agent.fem_selector validate
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.join(HERE, "cluster_jobs", "kinn_fem_result.json")
MATERIAL = {"plate_le": "linear_elastic", "plate_nh": "neo_hookean"}
CPU_ONLY = {"skfem_pardiso_cpu"}


def measurements(path=EVIDENCE, exclude=None):
    """{material: {impl: [(n_dof, seconds), ...]}}; exclude = (material, n_dof) left out."""
    d = json.load(open(path))
    out = {}
    for r in d["fem"]:
        if r.get("failed"):
            continue
        m = MATERIAL[r["problem"]]
        if exclude and (m, r["n_dof"]) == exclude:
            continue
        out.setdefault(m, {}).setdefault(r["impl"], []).append((r["n_dof"], r["seconds"]))
    for m in out:
        for im in out[m]:
            out[m][im].sort()
    return out


def predict_time(points, n):
    x = [math.log(p[0]) for p in points]
    y = [math.log(p[1]) for p in points]
    t = math.log(n)
    if len(x) == 1:
        return math.exp(y[0] + (t - x[0]))
    if t <= x[0]:
        i = 0
    elif t >= x[-1]:
        i = len(x) - 2
    else:
        i = max(k for k in range(len(x) - 1) if x[k] <= t)
    s = (y[i + 1] - y[i]) / (x[i + 1] - x[i])
    return math.exp(y[i] + s * (t - x[i]))


def choose(material, n_dof, gpu=True, meas=None):
    meas = meas or measurements()
    cand = {im: predict_time(pts, n_dof) for im, pts in meas[material].items()
            if gpu or im in CPU_ONLY}
    best = min(cand, key=cand.get)
    return {"implementation": best, "predicted_seconds": cand[best],
            "candidates": dict(sorted(cand.items(), key=lambda kv: kv[1])),
            "reason": f"smallest predicted solve time at {n_dof} unknowns ({material}, "
                      f"{'GPU available' if gpu else 'CPU only'}); all implementations give the same "
                      "accuracy on the same mesh"}


def choose_element(material, tol):
    """3 Dec: the element with the smallest CPU time to the strain-energy accuracy tol on the problem
    of this material class in the element-choice study (repeated timings). Between the measured
    accuracies the next stricter one is used."""
    sc = json.load(open(os.path.join(HERE, "element_study_score_retimed_posthoc.json")))
    prob = "plate_le" if material == "linear_elastic" else "plate_nh"
    tols = sorted((float(t) for t in sc["problems"][prob]), reverse=True)
    use = next((t for t in tols if t <= tol), tols[-1])
    ent = sc["problems"][prob][f"{use:g}"]
    return {"element": ent["cheapest"], "at_accuracy": use, "seconds": ent["seconds"],
            "reason": f"cheapest element to a strain-energy accuracy of {use:g} in the element-choice "
                      f"study ({prob}, CPU)"}


def validate(log=print):
    full = measurements()
    rows = []
    for m, impls in full.items():
        sizes = sorted({n for pts in impls.values() for n, _ in pts})
        for n in sizes[1:]:                                    # the smallest has no left neighbour
            meas = measurements(exclude=(m, n))
            ch = choose(m, n, meas=meas)["implementation"]
            actual = {im: dict(pts)[n] for im, pts in impls.items() if n in dict(pts)}
            best = min(actual, key=actual.get)
            rows.append({"material": m, "n_dof": n, "chosen": ch, "fastest": best,
                         "regret": actual[ch] / actual[best]})
            log(f"{m:15s} {n:7d}: chosen {ch:28s} fastest {best:28s} regret {rows[-1]['regret']:.2f}")
    res = {"rows": rows, "hit_rate": sum(r["chosen"] == r["fastest"] for r in rows) / len(rows),
           "within_1.2": sum(r["regret"] <= 1.2 for r in rows) / len(rows),
           "max_regret": max(r["regret"] for r in rows),
           "default_gpu_direct_regret": None}
    # baseline: always torch-fem direct on the GPU (the obvious default)
    reg = []
    for r in rows:
        a = {im: dict(pts)[r["n_dof"]] for im, pts in full[r["material"]].items()}
        reg.append(a["torchfem_direct"] / min(a.values()))
    res["default_gpu_direct_regret"] = {"mean": sum(reg) / len(reg), "max": max(reg)}
    json.dump(res, open(os.path.join(HERE, "fem_selector_validation.json"), "w"), indent=1)
    log(f"hit rate {res['hit_rate']:.0%}, within 1.2x {res['within_1.2']:.0%}, max regret {res['max_regret']:.2f}; "
        f"always torch-fem direct: mean regret {res['default_gpu_direct_regret']['mean']:.2f}, "
        f"max {res['default_gpu_direct_regret']['max']:.2f}")
    return res


if __name__ == "__main__":
    {"validate": validate}[sys.argv[1]]()
