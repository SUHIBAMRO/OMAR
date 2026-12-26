"""Check of every number in the report section "Checks of the agent's own methods" (26 Dec 2026; LP and BSA 27 Dec).

The report (Claude Doc for Professor Rabczuk, Section 4, the summary bullet and the predictions table) prints the
numbers below. Each is recomputed here from the stored score and result files and compared with the printed value
at the printed precision. Exit code 1 if any differs.

    python -m omar_pfem.verification_agent.report_agent_rounds_check
Output: report_agent_rounds_check.json
"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "report_agent_rounds_check.json")


def J(name):
    return json.load(open(os.path.join(HERE, name)))


def claims():
    cb, cf, ce, cebc, st, qa = (J(f) for f in ("cb_score.json", "cf_score.json", "ce_score.json",
                                               "ce_score_bc.json", "st_score.json", "qa_score.json"))
    qc, summ = J("qa_consequences.json"), J("agent_rounds_summary.json")
    out = []

    def add(label, printed, value, digits=None, pct=False, upper=False):
        v = 100 * value if pct else value
        if upper:  # "at most" / "up to": the printed value must bound the computed one
            ok = v <= printed
        else:
            ok = (round(v, digits) == printed) if digits is not None else (v == printed)
        out.append({"claim": label, "printed": printed, "computed": v, "ok": bool(ok)})

    # totals
    n_pred = sum(len(J(f)["hypotheses"]) for f in ("cb_score.json", "cf_score.json", "ce_score.json",
                                                    "st_score.json", "qa_score.json"))
    n_conf = sum(v["prediction_confirmed"] for f in ("cb_score.json", "cf_score.json", "ce_score.json",
                                                     "st_score.json", "qa_score.json")
                 for v in J(f)["hypotheses"].values())
    add("predictions registered (CB CF CE ST QA)", 24, n_pred)
    add("predictions confirmed (CB CF CE ST QA)", 17, n_conf)
    # 27 Dec: rounds LP (in the same list) and BSA (after round BS) added
    lp, bsa = J("lp_score.json"), J("bsa_score.json")
    n6 = n_pred + len(lp["hypotheses"])
    c6 = n_conf + sum(v["prediction_confirmed"] for v in lp["hypotheses"].values())
    add("six rounds: predictions registered", 29, n6)
    add("six rounds: predictions confirmed", 21, c6)
    nb_, cb_ = len(bsa["hypotheses"]), sum(v["prediction_confirmed"] for v in bsa["hypotheses"].values())
    inc = sum(v["verdict"] == "INCONCLUSIVE" for f in (lp, bsa) for v in f["hypotheses"].values())
    add("LP/BSA inconclusive", 0, inc)
    add("report total registered (150 + new)", 184, 150 + n6 + nb_)
    add("report total confirmed (100 + new)", 125, 100 + c6 + cb_)
    add("report total refuted (46 + new)", 55, 46 + (n6 - c6) + (nb_ - cb_))
    # CB
    add("CB scored predictions", 109, cb["n_scored"])
    add("CB Brier certain", 0.367, cb["scores"]["certain"]["brier"], 3)
    add("CB Brier record-based (direction)", 0.249, cb["scores"]["direction"]["brier"], 3)
    add("CB Brier p = 0.5", 0.250, cb["scores"]["half"]["brier"], 3)
    # CF
    S = cf["summary"]
    add("CF decisions", 48984, S["conformal_0.1"]["all"]["n"])
    add("CF misses alpha 0.10 (%)", 8.9, S["conformal_0.1"]["all"]["acc_miss"], 1, True)
    add("CF misses alpha 0.05 (%)", 4.6, S["conformal_0.05"]["all"]["acc_miss"], 1, True)
    add("CF improved memory misses (%)", 1.4, S["improved"]["all"]["acc_miss"], 1, True)
    a = summ["CF"]
    add("CF NB measure improved (%)", 4.9, a["miss_all_nb_definition"]["improved"], 1, True)
    add("CF NB measure alpha 0.10 (%)", 10.0, a["miss_all_nb_definition"]["conformal_0.1"], 1, True)
    add("CF NB measure alpha 0.05 (%)", 6.8, a["miss_all_nb_definition"]["conformal_0.05"], 1, True)
    add("CF '>8' of feasible alpha 0.10 (%)", 2.5, a["over_conservative_of_feasible"]["conformal_0.1"], 1, True)
    g = max(v["acc_miss"] for k, v in S["conformal_0.1"].items() if k != "all" and v and v["n"] >= 100)
    add("CF largest group miss (%)", 10.2, g, 1, True)
    # CE
    c = ce["summary"]
    add("CE predictions", 633, c["n"])
    add("CE within factor 2 (%)", 92.1, c["within_0.5_2"], 1, True)
    add("CE rank correlation", 0.91, c["spearman"], 2)
    add("CE median cost (%)", 3.3, c["cost_ratio_median"], 1, True)
    add("CE false accepts at 3%", 3, c["decisions"]["0.03"]["false_accepts"])
    rows = J("ce_result.json")["rows"]
    rb = J("ce_result_bc.json")["rows"]
    fa = sorted(r["true_rel_L2"] for r in rows if r["eta"] <= 0.015 and r["true_rel_L2"] > 0.03)
    add("CE false accepts smallest error (%)", 6.6, fa[0], 1, True)
    add("CE false accepts largest error (%)", 7.0, fa[-1], 1, True)
    add("CE false accepts all class H", 1, float(all(r["class"].startswith("H") for r in rows
                                                     if r["eta"] <= 0.015 and r["true_rel_L2"] > 0.03)))
    add("CE reference self-estimate", 2.1e-11, float(f"{c['reference_self_eta_max']:.1e}"))
    b = cebc["summary"]
    add("CE-bc within factor 2 (%)", 96.8, b["within_0.5_2"], 1, True)
    add("CE-bc rank correlation", 0.97, b["spearman"], 2)
    add("CE-bc false accepts at 1% and 3%", 0, b["decisions"]["0.01"]["false_accepts"] + b["decisions"]["0.03"]["false_accepts"])
    add("CE-bc median cost (%)", 7.4, b["cost_ratio_median"], 1, True)
    add("CE-bc one step lowers error about 10x (median factor)", 10,
        1 / np.median([r["true_rel_L2_corrected"] / r["true_rel_L2_bc"] for r in rb]), 0)
    fa_keys = {(r["class"], r["source"], r["i"]) for r in rows if r["eta"] <= 0.015 and r["true_rel_L2"] > 0.03}
    add("CE support miss of the false accepts, up to 0.8% of max |u|", 0.8,
        max(r["support_violation"] for r in rb if (r["class"], r["source"], r["i"]) in fa_keys), 1, True, True)
    # ST
    t = st["summary"]
    add("ST classes", 12, t["n_classes"])
    add("ST misses (%)", 4.2, t["acc_miss_all"], 1, True)
    add("ST scorable decisions", 96, t["n_picked"])
    add("ST time within factor 2 (%)", 82.7, t["time_within_2"], 1, True)
    add("ST stress 1% met (of 3)", 2, round(t["stress1_pick_meets"] * t["n_stress1"]))
    se = J("st_score_exact.json")["hypotheses"]["ST1"]
    add("ST1 exact post hoc confirmed", 1, float(se["prediction_confirmed"]))
    # QA
    q = qa["summary"]
    add("QA hand-made rows reproduced", 70, q["handmade_rows_matching"])
    add("QA NB classes reproduced", 40, q["nb_units_matching_stored"])
    add("QA QA2 share (%)", 97.7, q["qa2_share"], 1, True)
    add("QA QA3 share (%)", 98.9, q["qa3_share"], 1, True)
    from omar_pfem.verification_agent import round_qa as RQ
    for s_ in ("handmade", "nb"):
        o, e = defaultdict(list), defaultdict(list)
        for u in RQ.load(s_):
            for r in u.get("levels", []):
                if r["n"] == 8 and "old" in r:
                    o[u["class"]].append(r["old"]["stress_L2"])
                    e[u["class"]].append(r["exact"]["stress_L2"])
        ch = {k: np.mean(e[k]) / np.mean(o[k]) - 1 for k in o}
        if s_ == "handmade":
            add("QA level-8 stress fall, square hole (%)", 20, -ch["E_nh_square_hole"], 0, True)
            add("QA level-8 stress fall, Cook panel (%)", 7, -ch["B_nh_cook"], 0, True)
            add("QA others at most 1.4% (%)", 1.4, max(abs(v) for k, v in ch.items()
                                                    if k not in ("E_nh_square_hole", "B_nh_cook")), 1, True, True)
        else:
            add("QA NB at most 2% (%)", 2, max(abs(v) for v in ch.values()), 0, True, True)
    add("QA break-even values changed", 0, len(qc["breakeven_changes"]))
    add("QA break-even values", 134, int(qc["breakeven_rows_checked"]))
    add("QA L2 operators worse than level 2", 128, qc["level2_claim"]["models"] - len(qc["level2_claim"]["not_worse"]))
    add("QA L2 operators all worse", 1, float(qc["level2_claim"]["worse_all"]))
    m = qc["matched_levels_transolver_film_l2h1_seed0"]
    moved = [(k, q) for k, v in m.items() for q, w in v.items() if w["level_old"] != w["level_exact"]]
    add("QA matched levels that move (only square hole, stress)", 1,
        float(moved == [("E_nh_square_hole", "stress_L2")]))
    w = m["E_nh_square_hole"]["stress_L2"]
    add("QA square hole moves from beyond 8 to 8", 1, float(w["level_old"] == ">8" and w["level_exact"] == 8))
    # LP
    ex = J("knowledge_experiment_nb.json")["excluded"]
    add("LP excluded classes", 918, len(ex))
    add("LP excluded classes run", 918, lp["excluded_done"])
    add("LP controls", 20, lp["control_done"])
    add("LP controls same reference", 20, lp["control_same_reference"])
    add("LP controls recovered", 20, lp["control"]["control"].get("recovered", 0))
    add("LP controls limited", 0, lp["control"]["control"].get("limited", 0))
    add("LP solver-failure classes", 818, lp["solver_failures"])
    add("LP solver-failure recovered", 1, lp["solver_recovered"])
    lim = lp["limited_both_meshes"] + lp["limited_finest_only"]
    add("LP limited", 817, lim)
    add("LP no-reference classes", 100, lp["no_reference_classes"])
    add("LP no-reference recovered", 0, lp["no_reference_recovered"])
    add("LP both meshes", 191, lp["limited_both_meshes"])
    h = lp["hypotheses"]
    add("LP confirmed", 4, sum(v["prediction_confirmed"] for v in h.values()))
    add("LP4 refuted", 1, float(not h["LP4"]["prediction_confirmed"]))
    add("LP3 predicted false and confirmed", 1, float(h["LP3"]["prediction"] is False and h["LP3"]["prediction_confirmed"]))
    P = J("lp_posthoc.json")
    add("LP post hoc labelled", 1, float(P["posthoc"] is True))
    add("LP post hoc limited", 817, P["limited_classes"])
    add("LP all limited singular corner", 817, sum(v for k, v in P["by_level_and_singular_corner"].items() if k.endswith("True")))
    add("LP finer only", 626, P["by_level"]["2n only"])
    add("LP coarser only", 0, P["by_level"].get("n only", 0))
    b = P["both_levels_same_point"]
    add("LP finer lower load (%)", 97, b["share_2n_lower"], 0, True)
    add("LP median load fraction finer", 0.24, b["lam_ok_2n_median"], 2)
    add("LP median load fraction coarser", 0.69, b["lam_ok_n_median"], 2)
    # BSA
    hb = bsa["hypotheses"]
    r = np.array(list(bsa["ratio_a100_over_h100"].values()))
    add("BSA models", 72, bsa["usable_models"])
    add("BSA same best batch (of 8)", 6, int(hb["BA2_same_best_batch"]["count"].split("/")[0]))
    add("BSA same best batch cases", 8, int(hb["BA2_same_best_batch"]["count"].split("/")[1]))
    add("BSA BS1 replicates (of 8)", 8, int(hb["BA4_bs1_replicates"]["count"].split("/")[0]))
    add("BSA BS2 replicates (of 8)", 8, int(hb["BA5_bs2_replicates"]["count"].split("/")[0]))
    add("BSA errors within 10%", 58, int(np.sum(np.abs(r - 1) <= 0.10)))
    add("BSA error pairs", 72, len(r))
    add("BSA ratio min", 0.83, r.min(), 2)
    add("BSA ratio max", 1.21, r.max(), 2)
    add("BSA ratio median", 0.98, float(np.median(r)), 2)
    add("BSA throughput cases same A100 model", 2, int(hb["BA1_throughput_a100"]["count"].split("/")[1]))
    add("BSA throughput >= 3x", 1, int(hb["BA1_throughput_a100"]["count"].split("/")[0]))
    add("BSA confirmed", 4, cb_)
    add("BSA BA3 refuted", 1, float(not hb["BA3_error_reproducible"]["prediction_confirmed"]))
    # open points (27 Dec): NB operator training progress at the last fetch
    add("NB DeepONet n=1000 classes at the last fetch", 95, J("ap_score_interim.json")["results"]["deeponet_n1000"]["n_classes"])
    return [x for x in out if x]


def main():
    out = claims()
    bad = [x for x in out if not x["ok"]]
    for x in out:
        print(("ok  " if x["ok"] else "BAD ") + f"{x['claim']}: printed {x['printed']}, computed {x['computed']:.6g}")
    print(f"{len(out) - len(bad)}/{len(out)} numbers agree")
    json.dump({"checks": out, "n": len(out), "n_bad": len(bad)}, open(OUT, "w"), indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
