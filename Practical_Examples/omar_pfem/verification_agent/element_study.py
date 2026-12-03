"""Element choice at matched accuracy: P1, P2, Q1, Q2 (3 Dec 2026; reply of 30 Nov, step 1 "element
choice"; pre-registration element_study_preregistration.json, frozen before any solve).

The same problems, loads, solver (scikit-fem + PARDISO, CPU) and post-processing for every element;
errors of the strain energy and the point displacements against the numerically verified references.
Linear elements use the vertices of the quadratic gmsh mesh (straight edges).

    python -m omar_pfem.verification_agent.element_study run       (solves; element_study_runs.json)
    python -m omar_pfem.verification_agent.element_study score     (element_study_score.json)
"""
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "element_study_runs.json")
PROBLEMS = {"plate_le": "plate_le", "plate_nh": "nh_plate_hole_pe"}
TARGETS = (1e-2, 1e-3, 1e-4, 1e-5)


def level(prob, n, element):
    import skfem as fem
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    base = "Q2" if element in ("Q1", "Q2") else "P2"
    msh, el = prob.build_mesh(n, None, base)
    if element == "P1":
        msh, el = fem.MeshTri(msh.p, msh.t), fem.ElementTriP1()
    elif element == "Q1":
        msh, el = fem.MeshQuad(msh.p, msh.t), fem.ElementQuad1()
    bv = fem.Basis(msh, fem.ElementVector(el), intorder=6 if element in ("P2", "Q2") else 4)
    D, fext = GA.dirichlet_and_load(prob, msh, bv)
    return {"msh": msh, "bv": bv, "D": D, "fext": fext, "n_dof": int(bv.N)}


def run(log=print):
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    pre = json.load(open(os.path.join(HERE, "element_study_preregistration.json")))
    rows = []
    for name, src in PROBLEMS.items():
        prob, ref = GA.problem(src)
        GA.solve_skfem_pardiso(prob, level(prob, 4, "P2"))          # warm-up
        for el, levels in pre["levels"].items():
            for n in levels:
                try:
                    L = level(prob, n, el)
                    u, meta = GA.solve_skfem_pardiso(prob, L)
                    q = GA.qois(prob, L, u)
                except Exception as e:
                    rows.append({"problem": name, "element": el, "n": n, "failed": f"{type(e).__name__}: {e!s:.150}"})
                    log(f"{name} {el} n={n} FAILED {e!s:.100}")
                    continue
                err = {k: abs(q[k] - ref[k]["value"]) / abs(ref[k]["value"]) for k in ref if k in q}
                rows.append({"problem": name, "element": el, "n": n, "n_dof": L["n_dof"],
                             "seconds": meta["seconds"], "rel_err": err})
                log(f"{name} {el} n={n:4d} dof={L['n_dof']:8d} {meta['seconds']:8.3f} s  "
                    f"energy {err.get('strain_energy', float('nan')):.2e}")
                if meta["seconds"] > 120:
                    break
    json.dump({"rows": rows}, open(OUT, "w"), indent=1)
    return rows


def retime(reps=5, max_seconds=2.0, log=print):
    """POST HOC robustness check (3 Dec, after the score): the solves under max_seconds are timed
    again reps times in one process after a warm-up of every element, and the median replaces the
    single timing in a separate file. The pre-registered score stays the one of the single timings."""
    from omar_pfem.verification_agent import gpu_fem_assessment as GA
    rows = json.load(open(OUT))["rows"]
    out = []
    for name, src in PROBLEMS.items():
        prob, _ = GA.problem(src)
        for el in ("P1", "P2", "Q1", "Q2"):
            GA.solve_skfem_pardiso(prob, level(prob, 4, el))
        for r in rows:
            r = dict(r)
            if r["problem"] == name and "failed" not in r and r["seconds"] <= max_seconds:
                L = level(prob, r["n"], r["element"])
                ts = [GA.solve_skfem_pardiso(prob, L)[1]["seconds"] for _ in range(reps)]
                r["seconds_single"], r["seconds"] = r["seconds"], float(np.median(ts))
                log(f"{name} {r['element']} n={r['n']}: {r['seconds_single']:.3f} -> median {r['seconds']:.3f} s")
            if r["problem"] == name:
                out.append(r)
    json.dump({"rows": out, "note": "post hoc: median of repeated timings for solves under 2 s"},
              open(OUT.replace(".json", "_retimed.json"), "w"), indent=1)
    return out


def time_to(rows, key, tol):
    """Log-log interpolation of CPU time at the first crossing of tol (None if not reached)."""
    r = sorted((x for x in rows if "failed" not in x and key in x["rel_err"]), key=lambda x: x["n_dof"])
    for a, b in zip(r, r[1:]):
        ea, eb = a["rel_err"][key], b["rel_err"][key]
        if ea <= tol:
            return a["seconds"]
        if eb <= tol < ea and ea > 0 and eb > 0:
            w = (math.log(ea) - math.log(tol)) / (math.log(ea) - math.log(eb))
            return math.exp(math.log(a["seconds"]) + w * (math.log(b["seconds"]) - math.log(a["seconds"])))
    if r and r[0]["rel_err"][key] <= tol:
        return r[0]["seconds"]
    return None


def score(path=None, out_name="element_study_score.json"):
    rows = json.load(open(path or OUT))["rows"]
    out = {"problems": {}, "predictions": {}}
    for name in PROBLEMS:
        R = [r for r in rows if r["problem"] == name]
        res = {}
        for tol in TARGETS:
            t = {el: time_to([r for r in R if r["element"] == el], "strain_energy", tol) for el in ("P1", "P2", "Q1", "Q2")}
            ok = {k: v for k, v in t.items() if v is not None}
            res[f"{tol:g}"] = {"seconds": t, "cheapest": min(ok, key=ok.get) if ok else None}
        out["problems"][name] = res
    P = out["problems"]
    s = lambda p, tol, el: P[p][f"{tol:g}"]["seconds"][el]
    out["predictions"]["E1"] = all(
        min(x for x in (s(p, 1e-4, "P2"), s(p, 1e-4, "Q2")) if x is not None) <
        min((x for x in (s(p, 1e-4, "P1"), s(p, 1e-4, "Q1")) if x is not None), default=math.inf) for p in P)
    out["predictions"]["E2"] = all(s(p, 1e-4, "P2") and s(p, 1e-4, "Q2") and
                                   max(s(p, 1e-4, "P2"), s(p, 1e-4, "Q2")) <= 2 * min(s(p, 1e-4, "P2"), s(p, 1e-4, "Q2"))
                                   for p in P)
    out["predictions"]["E3"] = all(P[p][f"{tol:g}"]["cheapest"] in ("P2", "Q2", None) for p in P for tol in TARGETS[1:])
    out["predictions"]["E4"] = s("plate_nh", 1e-5, "P1") is None and s("plate_nh", 1e-5, "Q1") is None
    json.dump(out, open(os.path.join(HERE, out_name), "w"), indent=1)
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    if sys.argv[1] == "retimed_score":
        score(OUT.replace(".json", "_retimed.json"), "element_study_score_retimed_posthoc.json")
    else:
        {"run": run, "score": score, "retime": retime}[sys.argv[1]]()
