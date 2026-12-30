"""Check of every number in the report section "Checks of the agent's own methods" (26 Dec 2026; LP and BSA 27 Dec; NC, QC, TS 27 Dec; MF 27 Dec; AL, GG 27 Dec; AL2 28 Dec; VB, AP, GGH, NB 29-30 Dec; the LS pilot in Section 6, 30 Dec).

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
    # 27 Dec, later: rounds NC, QC, TS added to the same list (nine rounds)
    nqt = [J(f) for f in ("nc_score.json", "qc_score.json", "ts_score.json")]
    n9 = n6 + sum(len(f["hypotheses"]) for f in nqt)
    c9 = c6 + sum(v["prediction_confirmed"] for f in nqt for v in f["hypotheses"].values())
    # 27 Dec, 01:30 UTC: round MF added to the same list (ten rounds)
    mfs = J("mf_score.json")
    n10 = n9 + len(mfs["hypotheses"])
    c10 = c9 + sum(v["prediction_confirmed"] for v in mfs["hypotheses"].values())
    add("ten rounds: predictions registered", 50, n10)
    add("ten rounds: predictions confirmed", 34, c10)
    nb_, cb_ = len(bsa["hypotheses"]), sum(v["prediction_confirmed"] for v in bsa["hypotheses"].values())
    inc = sum(v["verdict"] == "INCONCLUSIVE" for f in [lp, bsa, mfs] + nqt for v in f["hypotheses"].values())
    add("LP/BSA/NC/QC/TS/MF inconclusive", 0, inc)
    # 27 Dec, 11:00 UTC: rounds AL and GG (GG1, GG3, GG4 interim) added to the same list (twelve rounds)
    als, ggs = J("al_score.json"), J("gg_score.json")
    n12 = n10 + len(als["hypotheses"]) + len(ggs["hypotheses"])
    c12 = c10 + sum(v["prediction_confirmed"] for f in (als, ggs) for v in f["hypotheses"].values())
    add("AL/GG inconclusive", 0, sum(v["verdict"] == "INCONCLUSIVE" for f in (als, ggs) for v in f["hypotheses"].values()))
    # 28 Dec, 01:00 UTC: round AL2 added to the same list (thirteen rounds)
    a2 = J("al2_score.json")
    n13 = n12 + len(a2["hypotheses"])
    c13 = c12 + sum(v["prediction_confirmed"] for v in a2["hypotheses"].values())
    add("thirteen rounds: predictions registered (section + summary)", 64, n13)
    add("thirteen rounds: predictions confirmed (section + summary)", 43, c13)
    add("AL2 inconclusive", 0, sum(v["verdict"] == "INCONCLUSIVE" for v in a2["hypotheses"].values()))
    add("report total registered (150 + new)", 219, 150 + n13 + nb_)
    add("report total confirmed (100 + new)", 147, 100 + c13 + cb_)
    add("report total refuted (46 + new)", 68, 46 + (n13 - c13) + (nb_ - cb_))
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
    # NC (27 Dec)
    N = J("nc_score.json"); S = N["summary"]; rm = S["ratio_median"]; m = S["matched"]; bm = m["by_measure"]
    hn = N["hypotheses"]
    add("NC predictions", 633, S["n_rows"])
    add("NC ratio displacement", 0.18, rm["rel_L2"], 2)
    add("NC ratio energy", 0.08, rm["energy"], 2)
    add("NC ratio stress", 0.40, rm["stress_L2"], 2)
    add("NC cost / FEM level 8", 0.90, S["cost_over_fem8_median"], 2)
    add("NC cost / reference", 0.10, S["cost_over_reference_median"], 2)
    add("NC best below FEM8 stress (%)", 37, S["best_below_fem8_stress_share"], 0, True)
    add("NC best below FEM8 stress (%, table)", 36.7, S["best_below_fem8_stress_share"], 1, True)
    add("NC best predictions", 150, S["n_best"])
    add("NC matched cheaper", 117, m["nc_cheaper"])
    add("NC matched cases", 385, m["cases_with_level"])
    add("NC matched share (%)", 30, m["share"], 0, True)
    add("NC displacement cheaper", 59, bm["rel_L2"]["nc_cheaper"])
    add("NC displacement FEM cheaper", 45, bm["rel_L2"]["fem_cheaper"])
    add("NC stress cheaper", 10, bm["stress_L2"]["nc_cheaper"])
    add("NC stress FEM cheaper", 85, bm["stress_L2"]["fem_cheaper"])
    add("NC confirmed", 4, sum(v["prediction_confirmed"] for v in hn.values()))
    add("NC stress lower (%)", 82, S["stress_lower_share"], 0, True)
    add("NC stress lower (%, table)", 82.1, S["stress_lower_share"], 1, True)
    add("NC1 refuted", 1, float(not hn["NC1"]["prediction_confirmed"]))
    add("NC reaction ratio", 4.3, rm["reaction"], 1)
    rc = J("nc_reaction_check.json"); U = rc["units"]
    conv = [u for u in U if u["converged"]]
    add("NC reaction check units", 12, len(U))
    add("NC reaction check converged", 6, len(conv))
    add("NC reaction check all converged pass", 1, float(all(u["passes"] for u in conv)))
    add("NC reaction check final reaction (upper)", 2e-11, max(u["final_reaction"] for u in conv), upper=True)
    add("NC reaction check stuck all epoch 5", 6, sum(1 for u in U if u["stuck"] and "ep5" in u["source"]))
    add("NC reaction check post hoc", 1, float(rc["posthoc"] is True))
    # QC
    Q = J("qc_score.json"); q = Q["summary"]; hq = Q["hypotheses"]; d = q["descriptive"]
    add("QC full W/R/pt (%)", 84.9, q["full_W_R_pt_within"], 1, True)
    add("QC full W/R/pt pairs", 1898, q["n_full_W_R_pt"])
    add("QC full vm (%)", 85.3, q["full_vm_within"], 1, True)
    add("QC full vm pairs", 633, q["n_full_vm"])
    add("QC H8 pt (%)", 83.5, q["H8_pt_within"], 1, True)
    add("QC H8 cost / step", 0.38, q["H8_cost_over_step_median"], 2)
    add("QC conformal coverage (%)", 89.7, q["conformal_test_coverage"], 1, True)
    add("QC conformal pairs", 998, q["n_conformal_test"])
    add("QC confirmed", 5, sum(v["prediction_confirmed"] for v in hq.values()))
    add("QC5 refuted", 1, float(not hq["QC5"]["prediction_confirmed"]))
    add("QC lin R/pt (%)", 93.1, q["lin_R_pt_within"], 1, True)
    add("QC lin R/pt pairs", 1265, q["n_lin_R_pt"])
    add("QC lin pt alone (%)", 86.4, d["lin_pt"]["within_0.5_2"], 1, True)
    add("QC lin R ratio = 1 (identity)", 1, float(abs(d["lin_R"]["ratio_median"] - 1) < 1e-4))
    # TS
    T = J("ts_score.json"); ht = T["hypotheses"]
    c1, c3, s5 = (T["class_shift"][k] for k in ("rel_L2_0.01", "rel_L2_0.03", "stress_L2_0.05"))
    add("TS alpha", 0.1, T["alpha"]); add("TS delta", 0.1, T["delta"])
    add("TS 3% risk", 0.066, c3["test_risk"], 3)
    add("TS 3% accepted (%)", 71, c3["accept_share"], 0, True)
    add("TS 3% cost", 0.40, c3["cost_over_reference"], 2)
    add("TS 1% risk", 0.111, c1["test_risk"], 3)
    add("TS 1% accepted (%)", 60, c1["accept_share"], 0, True)
    add("TS 1% cost", 0.54, c1["cost_over_reference"], 2)
    add("TS random splits within alpha (%)", 95.5, T["random_splits"]["rel_L2_0.01"]["share_risk_le_alpha"], 1, True)
    add("TS confirmed", 3, sum(v["prediction_confirmed"] for v in ht.values()))
    add("TS oracle FEM 1% (s)", 0.32, c1["oracle_fem_mean_s"], 2)
    add("TS policy 1% (s)", 3.6, c1["cost_mean_s"], 1)
    add("TS reference (s)", 6.7, c1["reference_mean_s"], 1)
    add("TS stress 5% accepted (%)", 28.2, s5["accept_share"], 1, True)
    add("TS stress 5% risk", 0.132, s5["test_risk"], 3)
    # summary bullet
    add("summary NC lower factor", 2.5, 1 / rm["stress_L2"], 1)
    add("summary NC upper factor", 12, 1 / rm["energy"], 0)
    w = (q["full_W_R_pt_within"] * q["n_full_W_R_pt"] + q["full_vm_within"] * q["n_full_vm"]) / (q["n_full_W_R_pt"] + q["n_full_vm"])
    add("summary QC within factor 2 (%)", 85, w, 0, True)
    add("summary TS factor low", 11, c1["cost_mean_s"] / c1["oracle_fem_mean_s"], 0)
    add("summary TS factor high", 14, c3["cost_mean_s"] / c3["oracle_fem_mean_s"], 0)
    # MF (item, summary bullet, table rows)
    ms, P = mfs["summary"], J("mf_posthoc.json"); T = ms["table"]; C = sorted(ms["k"])
    kr = [ms["k_ratio"][c] for c in C]; k = [ms["k"][c] for c in C]
    add("MF level-8 cost low (%)", 7, min(kr), 0, True); add("MF level-8 cost high (%)", 36, max(kr), 0, True)
    add("MF k low", 7, min(k)); add("MF k high", 36, max(k))
    add("MF summary cost low (%)", 7, min(kr), 0, True); add("MF summary cost high (%)", 36, max(kr), 0, True)
    l8 = [T[f"{c}|L8"]["rel_L2"] for c in C]; fk = [T[f"{c}|Fk"]["rel_L2"] for c in C]
    add("MF L8 displacement low (%)", 1.0, min(l8), 1, True); add("MF L8 displacement high (%)", 2.6, max(l8), 1, True)
    add("MF Fk displacement low (%)", 3.0, min(fk), 1, True); add("MF Fk displacement high (%)", 12.6, max(fk), 1, True)
    add("MF L8 beats Fk (classes) = table MF3", 6, ms["L8_vs_Fk_L2"])
    add("MF fine-tuned lost to cost-matched at 25 (classes won)", 0, ms["MF25_vs_F25k_L2"])
    add("MF fine-tuned lost to cost-matched at 50 (classes won)", 0, ms["MF50_vs_F50k_L2"])
    add("MF stress MF25 < F25k (classes) = table MF4", 2, ms["MF25_vs_F25k_stress"])
    add("MF MF25 < F25 (classes) = table MF5", 4, ms["MF25_vs_F25_L2"])
    add("MF confirmed", 1, sum(v["prediction_confirmed"] for v in mfs["hypotheses"].values()))
    add("MF post hoc L8 < MF25", 6, P["counts_rel_L2"]["L8<MF25"]); add("MF post hoc L8 < MF50", 6, P["counts_rel_L2"]["L8<MF50"])
    add("MF post hoc L8 < F50k", 4, P["counts_rel_L2"]["L8<F50k"])
    le = [P["level8_label_error"][c]["rel_L2_mean"] for c in C]
    add("MF label error low (%)", 0.04, min(le), 2, True); add("MF label error high (%)", 0.25, max(le), 2, True)
    r = [P["operator_over_label_error"][c]["operator_L8_over_label_rel_L2"] for c in C]
    add("MF operator/label low", 4.5, min(r), 1); add("MF operator/label high", 49, max(r), 0)
    # AL (item, summary bullet, table rows); the cost comparison is post hoc
    import os as _os
    AC = ("B_nh_cook", "D_nh_two_holes", "E_nh_square_hole", "F_nh_notched_bar", "G_nh_stepped_plate", "H_nh_beam_hole")
    am, cv = als["summary"], als["summary"]["curves"]
    add("AL confirmed", 4, sum(v["prediction_confirmed"] for v in als["hypotheses"].values()))
    add("AL cert < random at 50 (classes) = table AL1", 6, am["cert_vs_random_at50"])
    add("AL cert < random over the curve (classes) = table AL2", 6, am["cert_vs_random_auc"])
    add("AL cert < ensemble at 50 (classes) = table AL3", 6, am["cert_vs_ensemble_at50"])
    add("AL cert@30 <= random@50 (classes) = table AL4", 2, am["cert30_le_random50"])
    rat = [cv[f"{c}|certificate"][-1] / cv[f"{c}|random"][-1] for c in AC]
    add("AL gain low (%)", 4, 1 - max(rat), 0, True); add("AL gain high (%)", 26, 1 - min(rat), 0, True)
    add("AL gain median (%) (item and summary)", 9, 1 - float(np.median(rat)), 0, True)
    eq = []
    for c in AC:
        x = np.mean([sum(e.get("certificate_seconds", 0) for e in J(_os.path.join("al_runs", c, f"certificate_seed{sd}.json"))["history"])
                     for sd in (0, 1)])
        eq.append(x / float(np.median(np.load(_os.path.join(HERE, "no_runs", c, "train.npz"))["seconds"])))
    add("AL scoring = labels low", 9, min(eq), 0); add("AL scoring = labels high", 64, max(eq), 0)
    add("AL scoring / 40 labels low", 0.2, min(eq) / 40, 1); add("AL scoring / 40 labels high", 1.6, max(eq) / 40, 1)
    # AL2 (item, summary bullet, five table rows); the reading of the margin is post hoc
    P2, m2 = a2["per_class"], a2["summary"]
    assert list(P2) == list(AC) and m2["random_reproduces_round_al"]
    add("AL2 confirmed", 2, sum(v["prediction_confirmed"] for v in a2["hypotheses"].values()))
    add("AL2 certsub scores per run", 80, {P2[c]["certsub"]["candidates_scored"] for c in AC}.pop())
    nw = [P2[c]["certificate"]["candidates_scored"] for c in AC]
    add("AL2 whole-pool scores per run low", 292, min(nw)); add("AL2 whole-pool scores per run high", 300, max(nw))
    rr = [P2[c]["label_seconds"] / P2[c]["candidate_seconds"] for c in AC]
    add("AL2 label/candidate low", 4.8, min(rr), 1); add("AL2 label/candidate high", 13.1, max(rr), 1)
    for s_, lo, hi in (("certificate", 72, 113), ("certsub", 56, 67)):
        ne = [P2[c][s_]["n_eq"] for c in AC]
        add(f"AL2 {s_} equal-cost labels low", lo, min(ne), 0); add(f"AL2 {s_} equal-cost labels high", hi, max(ne), 0)
    add("AL2 whole pool < random at 50 (classes) = table row 1", 6, m2["cert_lt_random_at50"])
    add("AL2 20 candidates < random at 50 (classes) = table row 2", 5, m2["certsub_lt_random_at50"])
    add("AL2 whole pool <= random at equal cost (classes) = table row 3", 6, m2["cert_le_random_equal_cost"])
    add("AL2 20 candidates <= random at equal cost (classes) = table row 4", 5, m2["certsub_le_random_equal_cost"])
    add("AL2 20 candidates within 5% of whole pool (classes) = table row 5", 3, m2["certsub_within_5pct_of_cert"])
    H2 = a2["hypotheses"]
    for k, want in zip(("AL5", "AL6", "AL7", "AL8", "AL9"), (1, 1, 0, 0, 0)):   # table: confirmed, confirmed, refuted x3
        add(f"AL2 table {k} confirmed (1) / refuted (0)", want, int(bool(H2[k]["prediction_confirmed"])))
    imp = [1 - P2[c]["random_curve"][8] / P2[c]["random_curve"][4] for c in AC]
    add("AL2 random 50->90 improvement low (%)", 1, min(imp), 0, True); add("AL2 random 50->90 improvement high (%)", 18, max(imp), 0, True)
    qc = [P2[c]["certificate"]["error_at_50"] / P2[c]["certificate"]["random_at_n_eq"] for c in AC]
    qs = [P2[c]["certsub"]["error_at_50"] / P2[c]["certsub"]["random_at_n_eq"] for c in AC]
    add("AL2 equal-cost margin whole pool low (%) (item + summary)", 1, 1 - max(qc), 0, True)
    add("AL2 equal-cost margin whole pool high (%) (item + summary)", 10, 1 - min(qc), 0, True)
    add("AL2 equal-cost margin 20 candidates lower (%)", 9, 1 - min(qs), 0, True)
    add("AL2 equal-cost margin 20 candidates higher (%)", 1, max(qs) - 1, 0, True)
    add("AL2 capped classes (B and G)", 2, sum(P2[c]["certificate"]["n_eq_capped"] for c in AC))
    add("AL2 capped: B", 1, int(P2["B_nh_cook"]["certificate"]["n_eq_capped"]))
    add("AL2 capped: G", 1, int(P2["G_nh_stepped_plate"]["certificate"]["n_eq_capped"]))
    rest = [c for c in AC if not P2[c]["certificate"]["n_eq_capped"]]
    add("AL2 uncapped classes", 4, len(rest))
    add("AL2 whole pool wins in the uncapped classes", 4,
        sum(P2[c]["certificate"]["error_at_50"] <= P2[c]["certificate"]["random_at_n_eq"] for c in rest))
    add("AL2 whole pool wins in every class at equal cost (summary)", 6, m2["cert_le_random_equal_cost"])
    # GG (item, summary bullet, table rows); GG1, GG3, GG4 final on 30 Dec (all 50 held-out classes have an NB result)
    gm, gp = ggs["summary"], J("gg_posthoc.json")
    add("GG confirmed", 3, sum(v["prediction_confirmed"] for v in ggs["hypotheses"].values()))
    from omar_pfem.verification_agent import round_gg as _G
    add("GG classes trained on", 350, len(_G.class_lists()[0]))
    add("GG samples", 21000, gm["pretrain"]["n_samples"])
    add("GG pretraining hours", 1.7, gm["pretrain"]["train_seconds"] / 3600, 1)
    add("GG zero-shot median (%)", 1.34, gm["zeroshot_median"], 2, True)
    add("GG fine-tuned median (%)", 0.41, gm["finetune_median"], 2, True)
    add("GG scratch median (%)", 3.0, gm["scratch_median"], 1, True)
    add("GG fine-tune seconds", 72, gp["stages"]["finetune"]["median_train_seconds"], 0)
    add("GG fine-tune beats scratch (of 50) = table GG2", 50, round(gm["finetune_beats_scratch_share"] * 50))
    add("GG NB FiLM training seconds (about 1,000)", 1000, round(gp["nb_same_held_classes"]["transolver_film"]["median_train_seconds"], -2))
    add("GG NB FiLM median on held-out (%)", 0.16, gm["nb_film_n100_median_held"], 2, True)
    add("GG held-out classes with NB (all 50)", 50, gm["n_held_with_nb"])
    add("GG fine-tuned beats NB (classes) = table GG3", 4, round(gm["finetune_beats_nb_film_share"] * gm["n_held_with_nb"]))
    add("GG NB better than fine-tuned (classes)", 46, gm["n_held_with_nb"] - round(gm["finetune_beats_nb_film_share"] * gm["n_held_with_nb"]))
    add("GG seen beats NB (classes) = table GG4", 0, round(gm["seen_beats_nb_film_share"] * gm["n_seen_with_nb"]))
    add("GG seen classes with NB = table GG4", 21, gm["n_seen_with_nb"])
    add("GG zero-shot / seen = table GG5", 1.55, gm["zeroshot_median"] / gm["seen_median"], 2)
    h1 = [gp["stages"][k]["median_rel_H1"] for k in ("seen", "zeroshot", "finetune", "scratch")]
    add("GG H1 low (%)", 28, min(h1), 0, True); add("GG H1 high (%)", 43, max(h1), 0, True)
    add("GG NB FiLM H1 (%)", 0.65, gp["nb_same_held_classes"]["transolver_film"]["median_rel_H1"], 2, True)
    # the interim score (git 2efbc103, 18 held-out classes with NB) had the same verdicts as the final one
    import subprocess
    old = json.loads(subprocess.run(["git", "-C", HERE, "show", "2efbc103:Practical_Examples/omar_pfem/verification_agent/gg_score.json"],
                                    capture_output=True, text=True, check=True).stdout)
    add("GG interim held-out classes with NB", 18, old["summary"]["n_held_with_nb"])
    add("GG verdicts unchanged from the interim score (1 = yes)", 1,
        int(all(old["hypotheses"][h]["verdict"] == ggs["hypotheses"][h]["verdict"] for h in ggs["hypotheses"])))
    ps = gp["probe_summary"]
    add("GG noise removal halves H1 (factor 1.8-2.3 -> printed 2)", 2, ps["H1_drop_factor_median"], 0)
    add("GG smallest quarter area at most (%)", 5, ps["smallest_quarter_area_share_max"], upper=True, pct=True)
    add("GG smallest quarter H1^2 share low (%)", 28, ps["smallest_quarter_H1sq_share_range"][0], 0, True)
    add("GG smallest quarter H1^2 share high (%)", 65, ps["smallest_quarter_H1sq_share_range"][1], 0, True)
    add("GG fine-tuned / NB on the same classes (summary)", 2.6,
        gp["gg_on_classes_with_nb"]["finetune_median_rel_L2"] / gm["nb_film_n100_median_held"], 1)
    # open points (27 Dec): NB operator training progress at the fetch of 27 Dec (replaced in the report on 29 Dec,
    # kept here as the record of the interim AP score)
    add("NB DeepONet n=1000 classes at the fetch of 27 Dec (interim AP)", 107,
        J("ap_score_interim.json")["results"]["deeponet_n1000"]["n_classes"])
    out += vb_ap_claims(n13, c13, nb_, cb_)
    out += ggh_claims()
    return [x for x in out if x]


def vb_ap_claims(n13, c13, nb_, cb_):
    """29 Dec 2026 (first portal fetch): round VB (Section 2 paragraph, summary bullet, 8 table rows, open point) and
    round AP final (Section 4 item, summary bullet, 5 table rows), the new totals and the NB progress."""
    from omar_pfem.verification_agent import round_vb as VB
    from omar_pfem.verification_agent import round_ap as A
    from omar_pfem.verification_agent import round_nb as NBR
    out = []

    def add(label, printed, value, digits=None, pct=False):
        v = 100 * value if pct else value
        ok = (round(v, digits) == printed) if digits is not None else (v == printed)
        out.append({"claim": label, "printed": printed, "computed": v, "ok": bool(ok)})

    S, H = J("vb_score.json"), J("vb_score.json")["hypotheses"]
    P = J("ap_score.json"); R, HP = P["results"], P["hypotheses"]
    assert P["note"] == "final", "round AP is not final"
    nv, cv = len(H), sum(v["prediction_confirmed"] for v in H.values())
    na, ca = len(HP), sum(v["prediction_confirmed"] for v in HP.values())
    add("VB registered (Section 2)", 8, nv); add("VB confirmed (Section 2, summary)", 7, cv)
    add("VB/AP inconclusive", 0, sum(v["verdict"] == "INCONCLUSIVE" for v in list(H.values()) + list(HP.values())))
    keys = [(c, a, lo, lv, s) for c in VB.FAMILIES for a in VB.ARCHS for lo in VB.LOSSES for lv in VB.LEVELS for s in VB.SEEDS]
    big = {k: VB._big(*k) for k in keys}
    div = [k for k in keys if big[k] is None]
    add("VB models with 1,000 samples", 144, len(keys)); add("VB diverged", 1, len(div))
    assert div == [("MS_B_steep", "transolver_film", "l2h1", "t1", 0)], div
    c1, c2 = H["VB1_data_smooth"]["count"].split("/"), H["VB2_data_steep"]["count"].split("/")
    add("VB halved, all pairs (n of n)", 143, int(c1[0]) + int(c2[0])); add("VB pairs", 143, int(c1[1]) + int(c2[1]))
    add("VB halved on the steep families (n of n)", 71, int(c2[0])); add("VB steep pairs", 71, int(c2[1]))
    m = S["median_ratio_1000_over_100"]
    d = sorted([m["smooth_deeponet"], m["steep_deeponet"]]); f = sorted([m["smooth_transolver_film"], m["steep_transolver_film"]])
    add("VB median ratio DeepONet low", 0.17, d[0], 2); add("VB median ratio DeepONet high", 0.18, d[1], 2)
    add("VB median ratio FiLM low", 0.12, f[0], 2); add("VB median ratio FiLM high", 0.19, f[1], 2)
    add("VB median error lowered from (times, summary)", 5, 1 / max(d + f), 0)
    add("VB median error lowered to (times, summary)", 9, 1 / min(d + f), 0)
    e = {a: [100 * VB._err(r) for k, r in big.items() if r and k[1] == a] for a in VB.ARCHS}
    add("VB FiLM error low (%)", 1.8, min(e["transolver_film"]), 1); add("VB FiLM error high (%)", 4.2, max(e["transolver_film"]), 1)
    add("VB DeepONet error low (%)", 2.6, min(e["deeponet"]), 1); add("VB DeepONet error high (%)", 7.2, max(e["deeponet"]), 1)
    for h, a, b in (("VB3_seed_spread", 37, 47), ("VB4_film_better", 35, 35), ("VB5_sobolev_H1", 71, 71),
                    ("VB6_coarser", 15, 143), ("VB7_ood_strain", 61, 72), ("VB8_es_accuracy", 127, 143)):
        x, y = H[h]["count"].split("/")
        add(f"{h} count (paragraph and table)", a, int(x)); add(f"{h} of", b, int(y))
    rb = [r for r in big.values() if r]
    fr = [r["exact"]["ood_freq"]["rel_L2"] / VB._err(r) for r in rb if r["train"] == "t2"]
    add("VB wavenumber factor low", 2.0, min(fr), 1); add("VB wavenumber factor high", 36, max(fr), 0)
    add("VB GPU hours", 199, S["train_hours_1000"], 0)
    hh = {a: [r["train_seconds"] / 3600 for r in rb if r["arch"] == a] for a in VB.ARCHS}
    add("VB DeepONet hours low", 0.26, min(hh["deeponet"]), 2); add("VB DeepONet hours high", 0.49, max(hh["deeponet"]), 2)
    add("VB FiLM hours low", 2.1, min(hh["transolver_film"]), 1); add("VB FiLM hours high", 3.0, max(hh["transolver_film"]), 1)
    # table: VB1..VB8 verdict words (confirmed / refuted) in the order of the rows
    for k, want in zip(sorted(H), (1, 0, 1, 1, 1, 1, 1, 1)):
        add(f"VB table {k} confirmed (1) / refuted (0)", want, int(bool(H[k]["prediction_confirmed"])))
    # AP final
    add("AP registered", 5, na); add("AP confirmed (item)", 2, ca)
    add("AP features", 13, len(A.FEATURES))
    add("AP minimum classes (pre-registered)", 150, A.MIN_CLASSES)
    dn, fl = R["deeponet_n1000"], R["transolver_film_n1000"]
    add("AP DeepONet classes", 289, dn["n_classes"]); add("AP DeepONet R2", 0.75, dn["loo_r2"], 2)
    add("AP DeepONet Spearman", 0.87, dn["loo_spearman"], 2); add("AP FEM-2 alone R2", 0.39, dn["loo_r2_fem2_only"], 2)
    add("AP coverage (%)", 91, dn["jackknife_plus_coverage"], 0, True)
    add("AP median width (decades)", 0.46, dn["jackknife_plus_median_width_decades"], 2)
    add("AP FiLM classes", 149, fl["n_classes"]); add("AP FiLM Spearman", 0.64, fl["loo_spearman"], 2)
    add("AP FiLM R2", 0.41, fl["loo_r2"], 2)
    add("AP curve within 1.5 (%)", 23, R["curve_within_1.5"], 0, True)
    pts = []
    snap = set(J("ap_score_files.json")["files"])          # NB files present when AP was scored final
    for dd in sorted(os.listdir(A.FINAL)):
        if dd.endswith("_generated"):
            t = {k: A.target(dd, "deeponet", k) for k in (100, 250, 1000)}
            if None not in t.values() and all(f"{dd}/deeponet_n{k}.json" in snap for k in (100, 250, 1000)):
                b = (t[250] - t[100]) / (np.log10(250) - np.log10(100))
                pts.append((t[250] + b * (np.log10(1000) - np.log10(250)), t[1000]))
    pp = np.array(pts)
    assert len(pp) == R["curve_n_classes"]
    add("AP curve overestimates (%)", 91, float(np.mean(pp[:, 0] > pp[:, 1])), 0, True)
    add("AP curve median overestimate factor", 2.2, float(10 ** np.median(pp[:, 0] - pp[:, 1])), 1)
    for k, want in zip(("AP1", "AP2", "AP3", "AP4", "AP5"), (1, 0, 1, 0, 0)):
        add(f"AP table {k} confirmed (1) / refuted (0)", want, int(bool(HP[k]["prediction_confirmed"])))
    # totals: fourteen rounds in Section 4 (thirteen + AP); report total adds VB and AP
    add("fourteen rounds: registered (section + summary)", 69, n13 + na)
    add("fourteen rounds: confirmed (section + summary)", 45, c13 + ca)
    add("report total registered", 232, 150 + n13 + nb_ + nv + na)
    add("report total confirmed", 156, 100 + c13 + cb_ + cv + ca)
    add("report total refuted", 72, 46 + (n13 - c13) + (nb_ - cb_) + (nv - cv) + (na - ca))
    # NB progress: printed since 29 Dec after the second portal fetch (see ggh_claims); AP stays at its 289 classes
    add("NB DeepONet n=1000 = AP classes", 289, dn["n_classes"])
    add("AP classes = DeepONet n=1000 files of the first fetch (ap_score_files.json)", 289,
        sum(f.endswith("/deeponet_n1000.json") for f in J("ap_score_files.json")["files"]))
    return out


def ggh_claims():
    """29 Dec 2026 (second portal fetch): round GGH (Section 5.4 item, summary sentence, 5 table rows); GGH5 final
    on 30 Dec with all 50 held-out classes; the fifteen-round totals (74/49). The report totals and NB: nb_claims()."""
    from omar_pfem.verification_agent import round_nb as NBR
    out = []
    def add(claim, printed, computed, nd=None, pct=False, upper=False):
        c = computed * 100 if pct else computed
        ok = (c <= printed + 1e-12) if upper else (round(c, nd) == printed if nd is not None else c == printed)
        out.append({"claim": claim, "printed": printed, "computed": float(c), "ok": bool(ok)})
    S = J("ggh_score.json"); sm = S["summary"]; a, b = sm["stages"]["ggh"], sm["stages"]["gg"]
    H = S["hypotheses"]; P = J(os.path.join("ggh_probe", "probe.json")); rows = P["rows"]; md = P["median"]
    assert S["interim"] is False
    add("GGH registered", 5, len(H)); add("GGH confirmed", 4, sum(bool(v["prediction_confirmed"]) for v in H.values()))
    for k, want in zip(("GGH1", "GGH2", "GGH3", "GGH4", "GGH5"), (1, 1, 1, 1, 0)):
        add(f"GGH table {k} confirmed (1) / refuted (0)", want, int(bool(H[k]["prediction_confirmed"])))
    add("GGH pretraining hours", 2.2, sm["pretrain_seconds"]["ggh"] / 3600, 1)
    add("GG pretraining hours (GGH item)", 1.7, sm["pretrain_seconds"]["gg"] / 3600, 1)
    add("GG zero-shot H1 (%)", 37.6, b["zeroshot"]["median_rel_H1"] * 100, 1)
    add("GGH zero-shot H1 (%) = table GGH2", 5.3, a["zeroshot"]["median_rel_H1"] * 100, 1)
    add("GG fine-tuned H1 (%) = table GGH1", 27.7, b["finetune"]["median_rel_H1"] * 100, 1)
    add("GGH fine-tuned H1 (%) = table GGH1, summary", 2.0, a["finetune"]["median_rel_H1"] * 100, 1)
    add("GGH fine-tune seconds", 64, a["finetune"]["median_train_seconds"], 0)
    add("GGH H1 lower than GG (of 50)", 50, round(sm["finetune_h1_lower_than_gg_share"] * 50))
    add("GGH zero-shot L2 (%)", 0.89, a["zeroshot"]["median_rel_L2"] * 100, 2)
    add("GGH fine-tuned L2 (%) = table GGH3", 0.21, a["finetune"]["median_rel_L2"] * 100, 2)
    add("GG zero-shot L2 (%)", 1.34, b["zeroshot"]["median_rel_L2"] * 100, 2)
    add("GG fine-tuned L2 (%) = table GGH3", 0.41, b["finetune"]["median_rel_L2"] * 100, 2)
    add("GGH fine-tune beats scratch (of 50) = table GGH4", 50, round(sm["finetune_beats_scratch_share"] * 50))
    add("GGH held-out classes with NB = table GGH5", 50, sm["n_held_with_nb"])
    r = sm["ggh_finetune_median_rel_H1_on_nb_classes"] / sm["nb_film_n100_median_rel_H1_held"]
    add("GGH / NB FiLM H1 = table GGH5, summary", 3.1, r, 1)
    add("NB FiLM H1 on held-out (%)", 0.65, sm["nb_film_n100_median_rel_H1_held"] * 100, 2)
    add("summary: fine-tuned H1 fell (times)", 14, b["finetune"]["median_rel_H1"] / a["finetune"]["median_rel_H1"], 0)
    add("probe samples", 9, len(rows))
    add("probe vM fine-tuned GG (%)", 6.8, md["gg_finetune"]["rel_vm_L1"] * 100, 1)
    add("probe vM fine-tuned GGH (%)", 1.1, md["ggh_finetune"]["rel_vm_L1"] * 100, 1)
    add("probe vM zero-shot GG (%)", 17.6, md["gg_zeroshot"]["rel_vm_L1"] * 100, 1)
    add("probe vM zero-shot GGH (%)", 5.3, md["ggh_zeroshot"]["rel_vm_L1"] * 100, 1)
    ih = sorted(x["ggh_finetune"]["inverted_qp"] for x in rows if x["ggh_finetune"]["inverted_qp"] > 0)
    add("probe GGH fine-tuned samples with inverted points", 2, len(ih))
    add("probe GGH inverted points (low)", 3, ih[0]); add("probe GGH inverted points (high)", 4, ih[-1])
    add("probe GG fine-tuned samples with inverted points", 9, sum(x["gg_finetune"]["inverted_qp"] > 0 for x in rows))
    # totals: fifteen rounds (fourteen + GGH) and the report total
    add("fifteen rounds: registered", 74, 69 + len(H))
    add("fifteen rounds: confirmed", 49, 45 + sum(bool(v["prediction_confirmed"]) for v in H.values()))
    out += nb_claims(232 + len(H), 156 + sum(bool(v["prediction_confirmed"]) for v in H.values()),
                     72 + sum(v["verdict"] != "INCONCLUSIVE" and not v["prediction_confirmed"] for v in H.values()))
    return out


def nb_claims(reg0, conf0, ref0):
    """30 Dec 2026 (third portal fetch): round NB operators final (Section 2.4 paragraph and Figure 7, summary bullet,
    6 table rows, open point, Section 7 totals). reg0/conf0/ref0 = report totals before NB1-NB6 (237/160/73)."""
    import statistics as st
    from omar_pfem.verification_agent import round_nb as NBR
    out = []
    def add(claim, printed, computed, nd=None):
        ok = round(computed, nd) == printed if nd is not None else computed == printed
        out.append({"claim": claim, "printed": printed, "computed": float(computed), "ok": bool(ok)})
    S = J("nb_score.json"); H = {k: v for k, v in S["hypotheses"].items() if not k.startswith("NBK")}; C = S["per_class"]
    don, film = NBR.lists(); film_s = [c for c in C if "transolver_film" in C[c]]
    F = os.path.join(NBR.OUT, "final")
    hv = lambda c, a_, n: os.path.exists(os.path.join(F, c, f"{a_}_n{n}.json"))
    add("NB DeepONet classes, all four sizes finished", 400, sum(all(hv(c, "deeponet", n) for n in (100, 250, 500, 1000)) for c in don))
    add("NB Transolver-FiLM classes, both sizes finished", 200, sum(all(hv(c, "transolver_film", n) for n in (100, 1000)) for c in film))
    add("NB usable DeepONet / FiLM classes", 600, S["usable"]["deeponet"] + S["usable"]["transolver_film"])
    raw = lambda c, a_, n: json.load(open(os.path.join(F, c, f"{a_}_n{n}.json")))
    add("NB diverged runs", 0, sum(bool(raw(c, "deeponet", n).get("diverged")) for c in don for n in (100, 250, 500, 1000))
        + sum(bool(raw(c, "transolver_film", n).get("diverged")) for c in film for n in (100, 1000)))
    L = lambda a_, n, k="test200_L2": [C[c][a_][str(n)][k] for c in (list(C) if a_ == "deeponet" else film_s)]
    med = lambda a_, n, k="test200_L2": st.median(L(a_, n, k)) * 100
    for n, want, nd in ((100, 0.22, 2), (250, 0.12, 2), (500, 0.070, 3), (1000, 0.038, 3)):
        add(f"NB DeepONet median L2 n={n} (%)", want, med("deeponet", n), nd)
    add("NB DeepONet median H1 n=100 (%)", 3.1, med("deeponet", 100, "test200_H1"), 1)
    add("NB DeepONet median H1 n=1000 (%)", 0.62, med("deeponet", 1000, "test200_H1"), 2)
    rd = st.median(a / b for a, b in zip(L("deeponet", 1000), L("deeponet", 100)))
    rf = st.median(a / b for a, b in zip(L("transolver_film", 1000), L("transolver_film", 100)))
    add("NB median factor DeepONet = table NB2", 0.20, rd, 2); add("NB median factor FiLM = table NB3", 0.22, rf, 2)
    add("NB FiLM median L2 n=1000 (%)", 0.037, med("transolver_film", 1000), 3)
    add("NB FiLM median H1 n=1000 (%)", 0.18, med("transolver_film", 1000, "test200_H1"), 2)
    add("NB FiLM L2 <= 0.1% (classes) = table NB6", 200, sum(x <= 1e-3 for x in L("transolver_film", 1000)))
    hd = {c: C[c]["deeponet"]["1000"]["test200_H1"] for c in film_s}
    add("NB FiLM H1 below DeepONet (classes) = table NB5", 200, sum(C[c]["transolver_film"]["1000"]["test200_H1"] < hd[c] for c in film_s))
    mono = sum(all(C[c]["deeponet"][str(a)]["test200_L2"] > C[c]["deeponet"][str(b)]["test200_L2"]
                   for a, b in ((100, 250), (250, 500), (500, 1000))) for c in C)
    add("NB DeepONet error falls at every step (classes) = table NB1", 400, mono)
    add("NB DeepONet halved (classes) = table NB2", 400, sum(a <= 0.5 * b for a, b in zip(L("deeponet", 1000), L("deeponet", 100))))
    add("NB FiLM halved (classes) = table NB3", 200, sum(a <= 0.5 * b for a, b in zip(L("transolver_film", 1000), L("transolver_film", 100))))
    tr = L("transolver_film", 1000, "train_s"); ge = L("transolver_film", 1000, "generation_s")
    add("NB FiLM n=1000 median training (h)", 2.8, st.median(tr) / 3600, 1)
    add("NB FiLM n=1000 longest training (h)", 5.6, max(tr) / 3600, 1)
    add("NB FiLM n=1000 median data generation (h)", 3.1, st.median(ge) / 3600, 1)
    be = lambda n: [C[c]["transolver_film"][str(n)]["qoi"]["rel_L2"] for c in film_s]
    b1, b2 = [st.median(q["break_even_batch1"] for q in be(n)) for n in (100, 1000)]
    add("NB break-even median n=100 (queries)", 94764, round(b1)); add("NB break-even median n=1000 (queries)", 909293, round(b2))
    add("NB break-even grew (classes) = table NB4", 200, sum(q2["break_even_batch1"] > q1["break_even_batch1"] for q1, q2 in zip(be(100), be(1000))))
    add("NB break-even upper bounds at n=1000 (classes)", 163, sum(bool(q.get("upper_bound")) for q in be(1000)))
    rb = st.median(q2["break_even_batch1"] / q1["break_even_batch1"] for q1, q2 in zip(be(100), be(1000)))
    add("NB 'about five times smaller' (1 = DeepONet and FiLM factors 4.5-5.5)", 1, int(4.4 <= 1 / rf <= 5.5 and 4.5 <= 1 / rd <= 5.5))
    add("NB 'about ten times larger' break-even (rounded median ratio)", 10, rb, 0)
    nconf = sum(bool(v["prediction_confirmed"]) for v in H.values())
    add("NB operator predictions registered", 6, len(H)); add("NB operator predictions confirmed", 5, nconf)
    for k, want in (("NB1_deeponet_monotone", 1), ("NB2_deeponet_gain", 1), ("NB3_film_gain", 1),
                    ("NB4_film_breakeven_grows", 1), ("NB5_film_vs_deeponet_H1", 1), ("NB6_film_L2_1e-3", 0)):
        add(f"NB table {k} confirmed (1) / refuted (0)", want, int(bool(H[k]["prediction_confirmed"])))
    add("NB memory predictions confirmed (open point)", 5, sum(bool(v["prediction_confirmed"]) for k, v in S["hypotheses"].items() if k.startswith("NBK")))
    # the report totals after NB (243/165/74) are no longer printed: the LS pilot follows (ls_claims)
    out += ls_claims(reg0 + len(H), conf0 + nconf,
                     ref0 + sum(v["verdict"] != "INCONCLUSIVE" and not v["prediction_confirmed"] for v in H.values()))
    return out


def ls_claims(reg0, conf0, ref0):
    """30 Dec 2026 (UTC; fourth portal fetch): round LS pilot (Section 6 paragraphs, table, Figures 24-25, summary
    bullet, the 10 rows of the predictions table, Section 7 totals, Section 8). reg0/conf0/ref0 = report totals before
    LSP1-LSP10 (243/165/74). Memory in SI gigabytes (round_ls stores ru_maxrss KiB / 1e6)."""
    import glob
    from omar_pfem.verification_agent import round_ls_figures as F
    out = []
    def add(claim, printed, computed, nd=None):
        ok = round(computed, nd) == printed if nd is not None else computed == printed
        out.append({"claim": claim, "printed": printed, "computed": float(computed), "ok": bool(ok)})
    sci = lambda x: float(f"{x:.2e}")
    S = J("ls_pilot_score.json"); H = S["hypotheses"]; P = S["per_body"]; B = F.ORDER; K = F.KIB_GB
    R = {b: F.rows(b) for b in B}
    for b in B:
        assert [r["n_dof"] for r in R[b]] == P[b]["n_dof"], ("rows and score disagree", b)
    # Table: finest level per body
    table = {"T1_plate_hole_tension": (64, 5906940, 8.28e-5, 32, 1916, 115.6, 53, 333525),
             "C2_cube_spherical_cavity": (48, 3515910, 9.97e-6, 12, 1177, 69.2, 30, 476940),
             "C3_twisted_cuboid": (64, 6923283, 5.95e-5, 32, 5868, 119.5, 41, 217119),
             "C4_hollow_sphere_pressure": (32, 5279445, 1.16e-4, None, 1682, 101.2, 26, 730479),
             "C5_grooved_shaft": (32, 3189639, 6.11e-4, None, 1679, 59.8, 43, 510156),
             "C6_L_bracket_bolt": (48, 3575190, 3.67e-4, None, 3965, 68.2, 109, 549432)}
    first = {b: next((l // 2 for l, d in P[b]["criterion"] if d <= 1e-4), None) for b in B}
    for b, (lv, nd, d, fp, t, m, k, g) in table.items():
        p, c = P[b], b[:2]
        add(f"LS table {c} finest level", lv, p["levels"][-1]); add(f"LS table {c} unknowns", nd, p["n_dof"][-1])
        add(f"LS table {c} d(n/2, n) at the finest level", d, sci(dict(p["criterion"])[p["levels"][-1]]))
        add(f"LS table {c} first pair, coarser level (0 = none)", fp or 0, first[b] or 0)
        add(f"LS table {c} CPU Newton time (s)", t, p["cpu_s"][-1], 0); add(f"LS table {c} memory (GB, SI)", m, p["peak_rss_GB"][-1] * K, 1)
        add(f"LS table {c} Krylov (max over the ladder)", k, max(p["max_cg"]))
        add(f"LS table {c} largest agreeing GPU solve", g, max(n for n, a in zip(p["n_dof"], p["gpu_agree"]) if a))
    # Section 6 paragraphs
    add("LS bodies above one million unknowns", 6, sum(P[b]["n_dof"][-1] >= 1e6 for b in B))
    add("LS largest solve (unknowns)", 6923283, max(P[b]["n_dof"][-1] for b in B))
    add("LS largest solve (million, intro, summary)", 6.9, max(P[b]["n_dof"][-1] for b in B) / 1e6, 1)
    kb = [v * K for v in S["kB_per_unknown"].values()]
    add("LS memory per unknown, min (kB)", 17.3, min(kb), 1); add("LS memory per unknown, max (kB)", 19.7, max(kb), 1)
    add("LSP9 outcome, at most (kB)", 19.7, H["LSP9_memory"]["value"] * K, 1)
    passing = [b for b in B if first[b]]
    add("LS bodies meeting the criterion (T1, C2, C3)", 3, len(passing))
    add("LS passing bodies are T1, C2, C3 (1 = yes)", 1, int([b[:2] for b in passing] == ["T1", "C2", "C3"]))
    add("LS C2 first pair coarser level", 12, first["C2_cube_spherical_cavity"])
    stop = {b: json.load(open(f)) for b in B for f in glob.glob(os.path.join(F.RUN, b, "stop_*.json"))
            if int(json.load(open(f))["level"]) > P[b]["levels"][-1]}
    add("LS C4 next level", 48, int(stop["C4_hollow_sphere_pressure"]["level"]))
    add("LS C4 next level memory estimate (GB, SI)", 397, stop["C4_hollow_sphere_pressure"]["mem_pred_GB"] * K, 0)
    add("LS C5 next level memory estimate (GB, SI)", 232, stop["C5_grooved_shaft"]["mem_pred_GB"] * K, 0)
    add("LS C6 next level memory estimate (GB, SI)", 180, stop["C6_L_bracket_bolt"]["mem_pred_GB"] * K, 0)
    q = S["c4_d_over_exact"]
    add("LS C4 d / exact, min", 1.11, min(x for _, x in q), 2); add("LS C4 d / exact, max", 1.13, max(x for _, x in q), 2)
    add("LS C4 pairs compared", 5, len(q)); add("LS C4 finest pair, finer level", 32, q[-1][0])
    c4 = P["C4_hollow_sphere_pressure"]
    add("LS C4 level 32 unknowns (million)", 5.3, dict(zip(c4["levels"], c4["n_dof"]))[32] / 1e6, 1)
    nd = lambda b, l: P[b]["n_dof"][P[b]["levels"].index(l)]
    coarse = [nd(b, first[b]) for b in passing]; fine = [nd(b, 2 * first[b]) for b in passing]
    add("LS reference (coarser level), min unknowns", 70335, min(coarse)); add("LS reference (coarser level), max unknowns", 1132095, max(coarse))
    add("LS finer level, min (million)", 0.48, min(fine) / 1e6, 2); add("LS finer level, max (million)", 6.9, max(fine) / 1e6, 1)
    cg = {b: max(P[b]["max_cg"]) for b in B}
    add("LS Krylov max on the five bodies other than C6", 53, max(v for b, v in cg.items() if b != "C6_L_bracket_bolt"))
    add("LS Krylov max on C6 = LSP2 outcome", 109, cg["C6_L_bracket_bolt"])
    c6 = P["C6_L_bracket_bolt"]
    add("LS C6 level of the Krylov maximum", 48, c6["levels"][c6["max_cg"].index(cg["C6_L_bracket_bolt"])])
    fb = {b: [(r["level"], r["cpu"].get("gmres_fallbacks", 0)) for r in R[b] if r["cpu"].get("gmres_fallbacks", 0)] for b in B}
    add("LS GMRES fallbacks only on C3 (level 8, once) and every C6 level (1 = yes)", 1,
        int({b for b, v in fb.items() if v} == {"C3_twisted_cuboid", "C6_L_bracket_bolt"} and fb["C3_twisted_cuboid"] == [(8, 1)]
            and [l for l, _ in fb["C6_L_bracket_bolt"]] == c6["levels"]))
    ok = [r for b in B for r in R[b] if r.get("gpu", {}).get("agree")]
    add("LS GPU levels agreeing (= LSP5 33 of 33)", 33, len(ok))
    add("LSP5 value is 33/33 (1 = yes)", 1, int(H["LSP5_gpu_agrees"]["value"] == "33/33"))
    add("LS largest agreeing GPU solve", 730479, max(r["n_dof"] for r in ok))
    fails = [r for b in B for r in R[b] if r.get("gpu", {}).get("failed")]
    oom = [r for r in fails if "ALLOC_FAILED" in r["gpu"]["failed"] or "out of memory" in r["gpu"]["failed"]]
    nc = [(r["body"], r["level"]) for r in fails if "no convergence" in r["gpu"]["failed"]]
    add("LS GPU out of memory, min (million)", 0.77, min(r["n_dof"] for r in oom) / 1e6, 2)
    add("LS GPU out of memory, max (million)", 2.3, max(r["n_dof"] for r in oom) / 1e6, 1)
    add("LS GPU out of memory, bodies", 5, len({r["body"] for r in oom}))
    add("LS GPU no convergence only C3 level 24 (1 = yes)", 1, int(len(nc) == 1 and nc[0][0].startswith("C3") and nc[0][1] == 24 and len(oom) + len(nc) == len(fails)))
    add("LS GPU bodies at >= 1e6 unknowns (LSP4 outcome)", 0, H["LSP4_gpu_million"]["value"])
    add("LS CPU time exponent (registered)", 0.86, H["LSP8_time_exponent"]["value"], 2)
    xs = [r["n_dof"] for b in B for r in R[b]]; ys = [r["cpu"]["newton_s"] for b in B for r in R[b]]
    add("LS CPU time exponent recomputed = registered (1 = yes)", 1, int(abs(F._fit(xs, ys) - H["LSP8_time_exponent"]["value"]) < 1e-12))
    un = {(b, R[b][i]["level"]): F._untimed_s(R[b], i) for b in B for i in range(len(R[b]))}
    add("LS untimed attempts, C3 level 64 (s)", 708, un[("C3_twisted_cuboid", 64)], 0)
    add("LS untimed attempts, C6 level 48 (s)", 5229, un[("C6_L_bracket_bolt", 48)], 0)
    add("LS untimed attempts are the C3 maximum and the only C6 one (1 = yes)", 1,
        int(max(v for (b, l), v in un.items() if b.startswith("C3")) == un[("C3_twisted_cuboid", 64)]
            and [l for (b, l), v in un.items() if b.startswith("C6") and v > 0] == [48]))
    ys2 = [r["cpu"]["newton_s"] + un[(b, r["level"])] for b in B for r in R[b]]
    add("LS exponent with untimed attempts", 0.89, F._fit(xs, ys2), 2)
    slow, thr = F._slowed(B)
    add("LS slowed levels (post hoc)", 15, len(slow))
    add("LS slowed threshold, highest rate from the drop on (us)", 1.69, thr, 2)
    drop = {}
    for b in B:
        rt = [F._krylov_rate_us(r) for r in R[b]]
        drop[b] = next(i for i in range(1, len(rt)) if rt[i] < rt[i - 1] / 3)
    ends = [R[b][drop[b] - 1]["wall_s_since_start"] / 60 for b in B]
    peak = [max(F._krylov_rate_us(r) for r in R[b][:drop[b]]) for b in B]
    fast = [F._krylov_rate_us(r) for b in B for r in R[b][drop[b]:]]
    add("LS slow-down ends, first (min)", 7, min(ends), 0); add("LS slow-down ends, last (min)", 42, max(ends), 0)
    add("LS slowed rate peak, min (us)", 6.3, min(peak), 1); add("LS slowed rate peak, max (us)", 21.8, max(peak), 1)
    add("LS normal rate, min (us)", 0.84, min(fast), 2); add("LS normal rate, max (us)", 1.7, max(fast), 1)
    keep = [(b, r) for b in B for r in R[b] if (b, r["level"]) not in slow]
    add("LS exponent without the slowed levels (post hoc)", 1.19, F._fit([r["n_dof"] for _, r in keep], [r["cpu"]["newton_s"] for _, r in keep]), 2)
    add("LS exponent without the slowed levels, with untimed attempts", 1.24,
        F._fit([r["n_dof"] for _, r in keep], [r["cpu"]["newton_s"] + un[(b, r["level"])] for b, r in keep]), 2)
    sp = [r["cpu"]["newton_s"] / r["gpu"]["newton_s"] for b in B for r in R[b] if (b, r["level"]) in slow]
    add("LS CPU/GPU ratio at the slowed levels, max", 90, max(sp), 0)
    normal = sorted([(r["cpu"]["newton_s"] / r["gpu"]["newton_s"], r["n_dof"], r["gpu"]["device"]) for b in B for r in R[b][drop[b]:]
                     if r.get("gpu", {}).get("agree")], key=lambda v: -v[0])
    add("LS GPU levels after the drop (C4 and C5 at level 16)", 2, len(normal))
    big_ns = sorted((b[:2], r["level"]) for b in B for r in R[b] if r.get("gpu", {}).get("agree") and r["n_dof"] >= 1e5 and (b, r["level"]) not in slow)
    add("LS non-slowed GPU levels >= 1e5 are C4 and C5 level 16 (1 = yes)", 1, int(big_ns == [("C4", 16), ("C5", 16)]))
    add("LS GPU levels after the drop are the same two (1 = yes)", 1,
        int(sorted((b[:2], r["level"]) for b in B for r in R[b][drop[b]:] if r.get("gpu", {}).get("agree")) == [("C4", 16), ("C5", 16)]))
    add("LS T1 first job: level 24 on level 16's mesh (superseded file, unknowns)", 106080,
        json.load(open(os.path.join(F.RUN, "T1_plate_hole_tension", "superseded_level_24.json")))["n_dof"])
    add("LS speed-up C4 (normal rate)", 12.3, normal[0][0], 1); add("LS speed-up C4 unknowns", 730479, normal[0][1])
    add("LS speed-up C4 on an A100 PCIe 40 GB (1 = yes)", 1, int(normal[0][2] == "NVIDIA A100-PCIE-40GB"))
    add("LS speed-up C5 (normal rate)", 4.3, normal[1][0], 1); add("LS speed-up C5 unknowns", 510156, normal[1][1])
    add("LS speed-up C5 on an A40 (1 = yes)", 1, int(normal[1][2] == "NVIDIA A40"))
    # predictions table rows, Section 6/7 counts, totals
    G = J("ls_pilot_preregistration.json")
    late = [k for a in G["amendments"] for k in a.get("new_hypothesis", {})]
    add("LS predictions registered before the pilot", 9, len(G["hypotheses_and_predictions"]))
    add("LS prediction registered later (LSP10)", 1, int(late == ["LSP10_d_tracks_exact"]))
    nconf = sum(bool(v["prediction_confirmed"]) for v in H.values())
    add("LS predictions registered", 10, len(H)); add("LS predictions confirmed", 8, nconf)
    for k, want in (("LSP1_newton_amg_converges", 1), ("LSP2_cg_iterations", 0), ("LSP3_million", 1), ("LSP4_gpu_million", 1),
                    ("LSP5_gpu_agrees", 1), ("LSP6_smooth_pass", 0), ("LSP7_bolt_fails", 1), ("LSP8_time_exponent", 1),
                    ("LSP9_memory", 1), ("LSP10_d_tracks_exact", 1)):
        add(f"LS table {k} confirmed (1) / refuted (0)", want, int(bool(H[k]["prediction_confirmed"])))
    add("LSP1 outcome: bodies (6 of 6)", 6, H["LSP1_newton_amg_converges"]["value"])
    add("LSP3 outcome: bodies (6 of 6)", 6, H["LSP3_million"]["value"])
    add("report total registered", 253, reg0 + len(H))
    add("report total confirmed", 173, conf0 + nconf)
    add("report total refuted", 76, ref0 + sum(v["verdict"] != "INCONCLUSIVE" and not v["prediction_confirmed"] for v in H.values()))
    add("report total inconclusive (unchanged by LS)", 0, sum(v["verdict"] == "INCONCLUSIVE" for v in H.values()))
    add("report total inconclusive (printed 4)", 4, reg0 + len(H) - (conf0 + nconf) - (ref0 + sum(
        v["verdict"] != "INCONCLUSIVE" and not v["prediction_confirmed"] for v in H.values())))
    # job limits, threads, GPUs, the T1 jobs and LSP9's registration units
    import re
    logs = [open(f).read() for f in glob.glob(os.path.join(HERE, "cluster_jobs", "ls.41*.out"))]
    bud = {m for t in logs for m in re.findall(r"budget ([\d.]+) h, memory limit ([\d.]+) GB", t)}
    assert len(bud) == 1, bud
    add("LS memory limit per job (GB, SI)", 154, float(next(iter(bud))[1]) * K, 0)
    add("LS solving time per job (h)", 20, float(next(iter(bud))[0]), 0)
    add("LS CPU threads (ls_job.sh)", 8, int(re.search(r"OMP_NUM_THREADS=(\d+)", open(os.path.join(HERE, "..", "..", "ls_job.sh")).read()).group(1)))
    gb = {"NVIDIA A100-PCIE-40GB": 40, "NVIDIA A100-SXM4-40GB": 40, "NVIDIA A40": 48, "NVIDIA L40S": 48}
    dev = {r["gpu"]["device"] for b in B for r in R[b] if r.get("gpu", {}).get("device")}
    add("LS GPU memory, smallest device (GB)", 40, min(gb[d] for d in dev)); add("LS GPU memory, largest device (GB)", 48, max(gb[d] for d in dev))
    t1 = R["T1_plate_hole_tension"]; k2 = next(i for i in range(1, len(t1)) if t1[i]["host"] != t1[i - 1]["host"])
    add("LS T1 second job, first level", 24, t1[k2]["level"]); add("LS T1 second job, last level", 64, t1[-1]["level"])
    add("LS T1 first job stopped before level 32 (stop_32.json, 1 = yes)", 1,
        int(json.load(open(os.path.join(F.RUN, "T1_plate_hole_tension", "stop_32.json")))["level"] == 32))
    add("LSP9 outcome in the registration's units (kB)", 19.2, H["LSP9_memory"]["value"], 1)
    add("LS load steps 2 only on C3 from level 12 and C6 level 48 (1 = yes)", 1,
        int({(b[:2], r["level"]) for b in B for r in R[b] if r["cpu"]["load_steps"] > 1}
            == {("C3", l) for l in P["C3_twisted_cuboid"]["levels"] if l >= 12} | {("C6", 48)}))
    return out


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
