"""Scoring of rounds NC and QC (rules frozen in nc_preregistration.json and qc_preregistration.json).

    python -m omar_pfem.verification_agent.round_ncqc score   -> nc_score.json, qc_score.json
"""
import json
import os

import numpy as np

from omar_pfem.verification_agent import round_ncqc as R

HERE = R.HERE
CAL_CLASSES = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole")
TEST_CLASSES = ("F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole")
ALPHA = 0.10
MATCH = ("rel_L2", "rel_H1", "energy", "stress_L2")


def fem_exact():
    out = {}
    for cls in {c for c, *_ in R.units()}:
        for r in json.load(open(os.path.join(HERE, "no_runs", cls, "qoi_fem_coarse_exact.json")))["rows"]:
            if not r.get("failed"):
                out[(cls, r["i"], r["n"])] = r
    return out


def _spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def score_nc(rows, log=print):
    fx = fem_exact()
    ok = [r for r in rows if "corrected" in r]
    lowered = [("corrected" in r) and r["corrected"]["stress_L2"] < r["raw"]["stress_L2"] for r in rows]
    s_r = np.array([r["raw"]["stress_L2"] for r in ok])
    s_c = np.array([r["corrected"]["stress_L2"] for r in ok])
    best = [r for r in rows if r["source"] == "cpu_0_ep200"]
    nc3 = [("corrected" in r) and r["corrected"]["stress_L2"] < fx[(r["class"], r["i"], 8)]["stress_L2"]
           for r in best]
    step_cost = np.array([r["nc_seconds"] / r["timing"]["fem8_seconds"] for r in ok])
    wins, reach, none = 0, 0, 0
    detail = {q: {"nc_cheaper": 0, "fem_cheaper": 0, "no_level_reaches": 0} for q in MATCH}
    for r in best:
        if "corrected" not in r:
            continue
        for q in MATCH:
            e = r["corrected"][q]
            lv = [n for n in R.LEVELS if (r["class"], r["i"], n) in fx and fx[(r["class"], r["i"], n)][q] <= e]
            if not lv:
                none += 1
                detail[q]["no_level_reaches"] += 1
                continue
            t_fem = min(r["timing"][f"fem{n}_seconds"] for n in lv)
            reach += 1
            if r["nc_seconds"] < t_fem:
                wins += 1
                detail[q]["nc_cheaper"] += 1
            else:
                detail[q]["fem_cheaper"] += 1
    summ = {
        "n_rows": len(rows), "n_corrected": len(ok), "n_best": len(best),
        "stress_lower_share": float(np.mean(lowered)),
        "stress_ratio_median": float(np.median(s_c / s_r)),
        "ratio_median": {m: float(np.median([r["corrected"][m] / r["raw"][m] for r in ok
                                             if r["raw"][m] > 0])) for m in R.MEASURES},
        "ratio_median_vs_pred_bc": {m: float(np.median([r["corrected"][m] / r["pred_bc"][m] for r in ok
                                                        if r["pred_bc"][m] > 0])) for m in R.MEASURES},
        "alpha_counts": {str(a): sum(1 for r in ok if r["alpha"] == a) for a in (1.0, 0.5, 0.25, 0.125, 0.0)},
        "repair_failed": len(rows) - len(ok),
        "best_below_fem8_stress_share": float(np.mean(nc3)),
        "cost_over_fem8_median": float(np.median(step_cost)),
        "cost_over_reference_median": float(np.median([r["nc_seconds"] / r["timing"]["reference_seconds"]
                                                       for r in ok])),
        "matched": {"nc_cheaper": wins, "cases_with_level": reach, "no_level_reaches": none,
                    "share": wins / reach if reach else None, "by_measure": detail},
        "reference_resolve_rel_diff_max": float(max(r["timing"]["reference_resolve_rel_diff"] or 0 for r in ok)),
    }
    pre = json.load(open(os.path.join(HERE, "nc_preregistration.json")))
    H = pre["hypotheses"]
    v = {"NC1": summ["stress_lower_share"] >= 0.90, "NC2": summ["stress_ratio_median"] <= 1 / 3,
         "NC3": summ["best_below_fem8_stress_share"] >= 0.50, "NC4": summ["cost_over_fem8_median"] <= 1.0,
         "NC5": (summ["matched"]["share"] or 0) >= 0.50}
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "nc_score.json"), "w"), indent=1)
    log("NC: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items()))
    return out


def _ratios(rows, est, qois):
    """(class, QoI, true error, estimate) for every prediction with a QoI block; a missing or non-finite estimate
    is kept as NaN (it counts as a failure); pairs whose true error is below 1e-5 |J(u_ref)| are left out."""
    out = []
    for r in rows:
        q = r.get("qc")
        if not q:
            continue
        for k in qois:
            e, J = q["true"][k], q["J_ref"][k]
            if abs(e) < 1e-5 * max(abs(J), 1e-30):
                continue
            blk = q.get(est)
            x = blk.get(k) if isinstance(blk, dict) else None
            out.append((r["class"], k, e, float(x) if x is not None and np.isfinite(x) else float("nan")))
    return out


def score_qc(rows, log=print):
    within = lambda L: float(np.mean([bool(np.isfinite(x)) and 0.5 <= x / e <= 2 for _, _, e, x in L])) if L else None
    full3 = _ratios(rows, "fullstar", ("W", "R", "pt"))
    fullvm = _ratios(rows, "fullstar", ("vm",))
    lin2 = _ratios(rows, "lin", ("R", "pt"))
    h8 = _ratios(rows, "H8", ("pt",))
    cost = [(r["qc"]["H8"]["seconds"] + r["qc"]["H8"]["mesh_seconds"]) /
            (r["certificate_seconds"] - r.get("repair_seconds", 0.0))
            for r in rows if r.get("qc") and "failed" not in r["qc"]["H8"]]
    cov, qhat = [], {}
    for k in ("W", "R", "pt"):
        cal = [abs(e) / abs(x) if np.isfinite(x) and x != 0 else np.inf
               for c, kk, e, x in full3 if kk == k and c in CAL_CLASSES]
        n = len(cal)
        qhat[k] = float(np.sort(cal)[min(n - 1, int(np.ceil((n + 1) * (1 - ALPHA))) - 1)]) if n else None
        cov += [bool(np.isfinite(x)) and abs(e) <= qhat[k] * abs(x)
                for c, kk, e, x in full3 if kk == k and c in TEST_CLASSES]
    desc = {}
    for est in ("fullstar", "full", "lin", "H4", "H8"):
        for k in R.QOIS:
            L = _ratios(rows, est, (k,))
            F = [(e, x) for *_, e, x in L if np.isfinite(x)]
            if len(F) > 2:
                desc[f"{est}_{k}"] = {"n": len(L), "n_finite": len(F), "within_0.5_2": within(L),
                                      "spearman_abs": _spearman([abs(e) for e, _ in F], [abs(x) for _, x in F]),
                                      "ratio_median": float(np.median([x / e for e, x in F]))}
    summ = {"full_W_R_pt_within": within(full3), "n_full_W_R_pt": len(full3),
            "full_vm_within": within(fullvm), "n_full_vm": len(fullvm),
            "lin_R_pt_within": within(lin2), "n_lin_R_pt": len(lin2),
            "H8_pt_within": within(h8), "n_H8_pt": len(h8),
            "H8_cost_over_step_median": float(np.median(cost)) if cost else None, "n_cost": len(cost),
            "conformal_qhat": qhat, "conformal_test_coverage": float(np.mean(cov)) if cov else None,
            "n_conformal_test": len(cov), "descriptive": desc,
            "H_failed": {f"H{n}": sum(1 for r in rows if r.get("qc") and "failed" in r["qc"][f"H{n}"])
                         for n in R.ADJ_LEVELS},
            "n_with_qoi_block": sum(1 for r in rows if r.get("qc")),
            "full_nonfinite": {k: sum(1 for r in rows if r.get("qc") and not np.isfinite(r["qc"]["full"][k]))
                               for k in R.QOIS}}
    pre = json.load(open(os.path.join(HERE, "qc_preregistration.json")))
    H = pre["hypotheses"]
    v = {"QC1": (summ["full_W_R_pt_within"] or 0) >= 0.80, "QC2": (summ["full_vm_within"] or 0) >= 0.70,
         "QC3": (summ["lin_R_pt_within"] or 0) >= 0.80, "QC4": (summ["H8_pt_within"] or 0) >= 0.70,
         "QC5": summ["H8_cost_over_step_median"] is not None and summ["H8_cost_over_step_median"] <= 1 / 3,
         "QC6": (summ["conformal_test_coverage"] or 0) >= 0.85}
    hyp = {k: H[k] | {"verdict": "TRUE" if v[k] else "FALSE",
                      "prediction_confirmed": bool(v[k]) == bool(H[k]["prediction"])} for k in H}
    out = {"preregistration_frozen": pre["frozen_utc"], "summary": summ, "hypotheses": hyp}
    json.dump(out, open(os.path.join(HERE, "qc_score.json"), "w"), indent=1)
    log("QC: " + ", ".join(f"{k} {h['verdict']}" for k, h in hyp.items()))
    return out


def score(log=print):
    rows = R.load()
    if len(rows) != 633:
        raise SystemExit(f"STOP: {len(rows)} of 633 units in ncqc_runs")
    score_nc(rows, log)
    score_qc(rows, log)
