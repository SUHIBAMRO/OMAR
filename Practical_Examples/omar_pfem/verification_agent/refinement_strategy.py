"""Choice of the refinement strategy by efficiency (30 Nov 2026, Professor Rabczuk's reply of 30 Nov:
"use g >= p/lambda at the relevant singular corners when recovering the optimal asymptotic rate is
the objective, but not in general. The agent should consider the QoI, mesh quality, numerical
conditioning and computational cost and finally choose the most efficient refinement strategy").

Candidate strategies (Q2 elements, general 2D domains of geometry2d):
  uniform       no grading
  intensity     the existing plan (remedy_intensity): grade only the corners whose local energy
                change is at least 10% of the total, each with g > p / lambda
  all_singular  grade every rate-limiting corner with lambda < p, each with g > p / lambda

Selection (a PREDEFINED PROCEDURE; the result is an autonomous decision of the agent in the sense
of 27 Nov because it chooses among scored candidates):
  1. pilot: solve every strategy at the levels PILOT (cheap);
  2. for each QoI and tolerance tol (relative), estimate the error of the finest pilot level from
     the last two pilot levels and the a-priori rate in N (2D: e ~ N^-beta, beta = min(p, lambda)
     over the corners that the strategy leaves ungraded, p if none), and the number of unknowns
     N_tol needed to reach tol;
  3. reject a strategy whose estimated condition number at N_tol exceeds KAPPA_MAX
     (kappa ~ (L / h_min)^2, h_min from the grading law of geometry2d), or whose pilot meshes
     are not valid;
  4. choose the strategy with the smallest N_tol (cost proxy: unknowns; ties go to the simpler
     strategy). With objective "optimal_rate" the rule is fixed: all_singular.

    python -m omar_pfem.verification_agent.refinement_strategy pilot|truth|score
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "refinement_strategy_runs")
PRE = os.path.join(HERE, "refinement_strategy_preregistration.json")
PILOT = (4, 8, 16)
TRUTH = (2, 4, 8, 16, 32, 64)
TOLS = (1e-2, 1e-3, 1e-4)
KAPPA_MAX = 1e12
DEGREE = 2
ORDER = ("uniform", "intensity", "all_singular")


# ------------------------------------------------------------------ test problems ----------
def _cells_to_domain(desc):
    from omar_pfem.verification_agent.generic2d import boundary_polygon
    s = desc.get("cell_size", 1)
    poly = [[x * s, y * s] for x, y, _ in boundary_polygon(desc)]
    d = {k: v for k, v in desc.items() if k not in ("cells", "cell_size")}
    d["domain"] = {"outer": poly, "holes": []}
    d["name"] = desc["name"] + "_g2d"
    d.setdefault("material", "linear_elastic")
    return d


def problems():
    """Linear elastic test problems with singular corners (fixed before any solve)."""
    out = []
    for g in ("cook_linear", "2206.14610", "t_bracket", "t4_step_plate", "t7_missing_modulus",
              "t5_quarter_cutout"):
        d = json.load(open(os.path.join(HERE, "autonomous_runs", g, "run.json")))["description"]
        d = {k: v for k, v in d.items() if k not in ("assumed",)}
        if "cells" in d:
            d = _cells_to_domain(d)
        d["name"] = "rs_" + d["name"]
        out.append(d)
    return out


# ------------------------------------------------------------------ strategies ------------
def plans(prob, uniform_rows):
    from omar_pfem.verification_agent import pipeline2d as P
    from omar_pfem.verification_agent.remedy import plan_grading
    sing = [c for c in prob.corners if c["rate_limiting"] and min(c["rate_limiting"]) < DEGREE]
    inten = P.plan_intensity(prob, uniform_rows)["plan"]
    allp = {"x": {}, "y": {}}
    for c in sing:
        g = plan_grading(min(c["rate_limiting"]), DEGREE)["g"]
        allp["x"][c["x"]] = max(allp["x"].get(c["x"], 0), g)
        allp["y"][c["y"]] = max(allp["y"].get(c["y"], 0), g)
    return {"uniform": None, "intensity": inten, "all_singular": allp}, sing


def graded_corners(prob, plan):
    """Corners that geometry2d grades with this plan (it matches a corner by its x OR its y)."""
    if not plan:
        return {}
    out = {}
    for c in prob.corners:
        g = max(plan["x"].get(c["x"]) or 0, plan["y"].get(c["y"]) or 0)
        if g:
            out[(c["x"], c["y"])] = g
    return out


def beta(prob, plan, sing):
    """A-priori rate in N of energy-type errors: min(p, lambda) over the singular corners that
    are not graded with g > p / lambda; p if there are none."""
    gc = graded_corners(prob, plan)
    b = float(DEGREE)
    for c in sing:
        lam = min(c["rate_limiting"])
        g = gc.get((c["x"], c["y"]), 0)
        if g * lam <= DEGREE:
            b = min(b, lam if not g else min(DEGREE, g * lam))
    return b


def kappa(prob, plan, n):
    L = prob.a
    h = L / n
    gmax = max(graded_corners(prob, plan).values(), default=0)
    hmin = h if not gmax else max(h * (h / L) ** (gmax - 1), 1e-6 * L)
    return (L / hmin) ** 2


def predict(rows, q, tol, b):
    """N needed for relative error tol, from the two finest pilot rows and the rate b in N."""
    r = sorted(rows, key=lambda r: r["n"])
    c, f = r[-2], r[-1]
    ratio = (f["n_dof"] / c["n_dof"]) ** b - 1.0
    e = abs(f[q] - c[q]) / ratio if ratio > 0 else float("inf")
    scale = abs(f[q]) or 1.0
    if e == 0:
        return {"N_tol": float(r[0]["n_dof"]), "e_fine": 0.0, "n_tol": r[0]["n"]}
    N = f["n_dof"] * (e / (tol * scale)) ** (1.0 / b)
    return {"N_tol": float(N), "e_fine_rel": e / scale, "n_tol": f["n"] * math.sqrt(N / f["n_dof"])}


def choose(prob, rows_by_strategy, q, tol, sing, plan_by, objective="efficiency"):
    if objective == "optimal_rate":
        return {"choice": "all_singular", "reason": "objective: optimal asymptotic rate (rule of 30 Nov)"}
    cand = {}
    for s in ORDER:
        b = beta(prob, plan_by[s], sing)
        p = predict(rows_by_strategy[s], q, tol, b)
        p["beta"] = b
        p["kappa"] = kappa(prob, plan_by[s], max(p["n_tol"], 1.0))
        p["feasible"] = p["kappa"] <= KAPPA_MAX
        cand[s] = p
    ok = [s for s in ORDER if cand[s]["feasible"]]
    best = min(ok, key=lambda s: (round(cand[s]["N_tol"], 6), ORDER.index(s)))
    return {"choice": best, "candidates": cand}


# ------------------------------------------------------------------ runs ------------------
def _make(desc):
    from omar_pfem.verification_agent import geometry2d as G2
    return G2.make(desc)


def _ladder(prob, key, levels, plan, log):
    from omar_pfem.verification_agent import pipeline2d as P
    return P.Ladders(prob, log=log).get(key, levels, plan, "Q2")


def pilot(log=print):
    os.makedirs(OUT, exist_ok=True)
    res = {}
    for d in problems():
        prob = _make(d)
        uni = _ladder(prob, "Q2 uniform", PILOT, None, log)
        plan_by, sing = plans(prob, uni)
        rows = {"uniform": uni}
        for s in ("intensity", "all_singular"):
            rows[s] = _ladder(prob, f"Q2 {s}", PILOT, plan_by[s], log) if plan_by[s] and (
                plan_by[s]["x"] or plan_by[s]["y"]) else uni
        ent = {"corners": [{"x": c["x"], "y": c["y"], "lam": min(c["rate_limiting"])} for c in sing],
               "plans": {s: plan_by[s] for s in ORDER}, "qois": list(prob.qois), "choices": {}}
        for q in prob.qois:
            if "gk_avg" in q or q.startswith("peak"):
                continue                       # point values and energy only (fixed rule)
            for tol in TOLS:
                ch = choose(prob, rows, q, tol, sing, plan_by)
                ent["choices"][f"{q}|{tol:g}"] = ch
                log(f"{d['name']:45s} {q:22s} tol {tol:g}: {ch['choice']}")
        res[d["name"]] = ent
    json.dump(res, open(os.path.join(OUT, "pilot.json"), "w"), indent=1, default=float)
    return res


def truth(log=print):
    """The ground truth: every strategy on TRUTH levels, and a reference value per QoI."""
    from omar_pfem.verification_agent import gates
    out = {}
    for d in problems():
        prob = _make(d)
        uni = _ladder(prob, "Q2 uniform", TRUTH, None, log)
        plan_by, sing = plans(prob, [r for r in uni if r["n"] in PILOT])   # the pilot's plans
        rows = {"uniform": uni}
        for s in ("intensity", "all_singular"):
            rows[s] = _ladder(prob, f"Q2 {s}", TRUTH, plan_by[s], log) if plan_by[s] and (
                plan_by[s]["x"] or plan_by[s]["y"]) else uni
        ent = {"rows": {s: [{k: r[k] for k in ("n", "n_dof") + tuple(prob.qois) if k in r}
                            for r in sorted(rows[s], key=lambda r: r["n"])] for s in ORDER},
               "reference": {}}
        for q in prob.qois:
            if "gk_avg" in q or q.startswith("peak"):
                continue
            best = None
            for s in ("all_singular", "intensity", "uniform"):
                rr = sorted(rows[s], key=lambda r: r["n"])
                g = gates.multilevel_convergence_gate([r["h"] for r in rr], [r[q] for r in rr],
                                                      order_window=(0.3, 8))
                if g.get("evidence") == "rate" and g.get("verdict") == "PASS" and (
                        best is None or g["uncertainty_fine"] < best[1]):
                    best = (g["fit_limit"], g["uncertainty_fine"], s)
            ent["reference"][q] = (None if best is None else
                                   {"value": best[0], "U_rel": best[1], "from": best[2]})
        out[d["name"]] = ent
        log(f"{d['name']}: references {ent['reference']}")
    json.dump(out, open(os.path.join(OUT, "truth.json"), "w"), indent=1, default=float)
    return out


def actual_cost(rows, q, ref, tol):
    """Unknowns at which the relative error first falls to tol (log-log interpolation between the
    two levels around it); inf if never within the TRUTH levels."""
    r = sorted(rows, key=lambda r: r["n"])
    err = [abs(x[q] - ref) / abs(ref) for x in r]
    for i, e in enumerate(err):
        if e <= tol:
            if i == 0:
                return float(r[0]["n_dof"])
            e0, e1 = err[i - 1], max(e, 1e-300)
            N0, N1 = r[i - 1]["n_dof"], r[i]["n_dof"]
            if e0 <= e1:
                return float(N1)
            t = (math.log(e0) - math.log(tol)) / (math.log(e0) - math.log(e1))
            return float(math.exp(math.log(N0) + t * (math.log(N1) - math.log(N0))))
    return float("inf")


def score():
    pre = json.load(open(PRE))
    pil = json.load(open(os.path.join(OUT, "pilot.json")))
    tru = json.load(open(os.path.join(OUT, "truth.json")))
    cases = []
    for name, ent in pil.items():
        t = tru[name]
        for key, ch in ent["choices"].items():
            q, tol = key.split("|")
            tol = float(tol)
            ref = t["reference"].get(q)
            if not ref or ref["U_rel"] > tol / 10:
                cases.append({"problem": name, "qoi": q, "tol": tol, "scored": False,
                              "why": "no reference with U <= tol/10"})
                continue
            act = {s: actual_cost(t["rows"][s], q, ref["value"], tol) for s in ORDER}
            best = min(act.values())
            c = ch["choice"]
            pred = ch["candidates"][c]["N_tol"]
            cases.append({"problem": name, "qoi": q, "tol": tol, "scored": True, "choice": c,
                          "actual": act, "best": min(act, key=act.get), "best_cost": best,
                          "chosen_cost": act[c], "within_1.5": act[c] <= 1.5 * best,
                          "predicted_N": pred,
                          "prediction_within_3": (math.isfinite(act[c]) and
                                                  1 / 3 <= pred / act[c] <= 3),
                          "chosen_fails_other_reaches": (not math.isfinite(act[c]) and
                                                         math.isfinite(best))})
    sc = [c for c in cases if c["scored"]]
    frac = lambda k: sum(c[k] for c in sc) / len(sc) if sc else 0.0
    probs = sorted({c["problem"] for c in sc})
    strict = [c for c in sc if c["tol"] == 1e-4]
    loose = [c for c in sc if c["tol"] == 1e-2]
    by_p = lambda cs: {p: [c["choice"] for c in cs if c["problem"] == p] for p in probs}
    s3 = by_p(strict)
    s4 = by_p(loose)
    out = {"n_scored": len(sc), "n_cases": len(cases),
           "S1_within_1.5": {"value": frac("within_1.5"), "confirmed": frac("within_1.5") >= 0.75},
           "S2_prediction_within_3": {"value": frac("prediction_within_3"),
                                      "confirmed": frac("prediction_within_3") >= 0.75},
           "S3_graded_at_1e-4": {"by_problem": s3, "confirmed": sum(any(x != "uniform" for x in v)
                                                                    for v in s3.values() if v)
                                 >= 0.5 * len([v for v in s3.values() if v])},
           "S4_uniform_at_1e-2": {"by_problem": s4, "confirmed": sum(any(x == "uniform" for x in v)
                                                                     for v in s4.values() if v)
                                  >= 0.5 * len([v for v in s4.values() if v])},
           "S5_never_fails_when_other_reaches": {"confirmed": not any(c["chosen_fails_other_reaches"]
                                                                       for c in sc)},
           "cases": cases, "preregistration_frozen": pre.get("frozen_utc")}
    json.dump(out, open(os.path.join(HERE, "refinement_strategy_score.json"), "w"), indent=1,
              default=float)
    for k, v in out.items():
        if k.startswith("S"):
            print(k, v)
    return out


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    {"pilot": pilot, "truth": truth, "score": score}[sys.argv[1]]()
