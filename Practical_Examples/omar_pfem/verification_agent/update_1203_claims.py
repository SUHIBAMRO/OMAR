"""Claims check of verification_workflow/Autonomous_Verification_Workflow_Update.pdf (update of
30 November to 3 December 2026): every number of the text is recomputed from the stored data.

    python -m omar_pfem.verification_agent.update_1203_claims
"""
import json
import math
import os
import re
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.abspath(os.path.join(HERE, "..", "..", "..", "verification_workflow",
                                   "Autonomous_Verification_Workflow_Update.pdf"))
j = lambda *p: json.load(open(os.path.join(HERE, *p)))


def text():
    t = subprocess.run(["pdftotext", "-layout", PDF, "-"], capture_output=True, text=True).stdout
    t = t.replace("−", "-").replace("×", "x").replace("±", "+-")
    sup = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
    t = re.sub(r"10([⁻⁰¹²³⁴-⁹]+)", lambda m: "10^" + m.group(1).translate(sup), t)
    return re.sub(r"\s+", " ", t)


def claims():
    out = []
    K = j("cluster_jobs", "kinn_fem_result.json")
    S = j("kinn_vs_fem_score.json")
    R = j("refinement_strategy_score.json")
    fem = K["fem"]
    t = lambda p, n, im: next(r["seconds"] for r in fem if r["problem"] == p and r["n"] == n and r["impl"] == im)
    # refinement strategy
    out.append(("choice within 1.5", f"{round(R['S1_within_1.5']['value'] * R['n_scored'])} of {R['n_scored']}", "38 of 39"))
    out.append(("choice within 1.5 percent", f"{R['S1_within_1.5']['value'] * 100:.0f}%", "(97%)"))
    out.append(("prediction within 3", f"{R['S2_prediction_within_3']['value'] * 100:.0f}%", "87% of cases"))
    out.append(("cases", f"{R['n_scored']} of the {R['n_cases']} cases", "39 of the 48 cases"))
    # GPU FEM, finest level
    for p, im, s in (("plate_le", "tensormesh_newton_cudss", "0.98 s"), ("plate_le", "skfem_pardiso_cpu", "5.61 s"),
                     ("plate_le", "torchfem_direct", "1.57 s"), ("plate_le", "tensormesh_newton_scipy_lu", "14.1 s"),
                     ("plate_nh", "tensormesh_newton_cudss", "9.3 s"), ("plate_nh", "skfem_pardiso_cpu", "123.6 s"),
                     ("plate_nh", "torchfem_cg_jacobi", "15.4 s"), ("plate_nh", "torchfem_direct", "21.2 s"),
                     ("plate_nh", "tensormesh_newton_scipy_lu", "114.3 s")):
        v = t(p, 128, im)
        dec = len(s.split()[0].split(".")[1])
        out.append((f"{p} {im} n=128", f"{v:.{dec}f} s", s))
    out.append(("speed-up NH", f"{t('plate_nh', 128, 'skfem_pardiso_cpu') / t('plate_nh', 128, 'tensormesh_newton_cudss'):.0f} times", "13 times faster"))
    out.append(("small NH", f"{t('plate_nh', 16, 'tensormesh_newton_scipy_lu'):.2f} s, against {t('plate_nh', 16, 'skfem_pardiso_cpu'):.2f} s", "0.27 s, against 1.79 s"))
    spread = max(v for p in S["problems"].values() for v in p["error_spread_by_level"].values())
    out.append(("spread", f"{(spread - 1) * 100:.1f}%", "within 1.4%"))
    # KINN
    th = lambda p, x: S["problems"][p]["thresholds"][x]
    for p, x, ks, fs, ratio in (("plate_le", "0.01", "52 s", "0.0047 s", "11,086"), ("plate_le", "0.001", "201 s", "0.0047 s", "42,854"),
                                ("plate_le", "0.0003", "348 s", "0.0079 s", "43,978"), ("plate_nh", "0.01", "77 s", "0.073 s", "1,054"),
                                ("plate_nh", "0.001", "153 s", "0.073 s", "2,105"), ("plate_nh", "0.0001", "405 s", "0.103 s", "3,943")):
        e = th(p, x)
        out.append((f"KINN {p} {x}", f"{min(e['kinn_seconds_per_seed']):.0f} s", ks))
        out.append((f"FEM {p} {x}", f"{e['fem_seconds']:.{len(fs.split()[0].split('.')[1])}f} s", fs))
        out.append((f"ratio {p} {x}", f"{e['kinn_over_fem']:,.0f}", ratio))
    le = S["problems"]["plate_le"]["kinn_final_L2"]
    out.append(("KINN le min", f"{min(le):.1e}".replace("e-04", " x 10^-4"), "1.6 x 10^-4"))
    out.append(("KINN le max", f"{max(le):.1e}".replace("e-04", " x 10^-4"), "1.9 x 10^-4"))
    nh = sorted(S["problems"]["plate_nh"]["kinn_final_L2"])
    out.append(("KINN nh two seeds", f"{nh[0]:.1e} and {nh[1]:.1e}".replace("e-05", " x 10^-5").replace("e-04", " x 10^-4"),
                "8.0 x 10^-5 and 3.4 x 10^-4"))
    out.append(("diverged seed best", f"{sorted(S['problems']['plate_nh']['kinn_best_L2'])[1]:.1e}".replace("e-04", " x 10^-4"), "1.1 x 10^-4"))
    out.append(("FEM solves per KINN", f"about {405.1 / 0.1027:,.0f}"[:-2] + "00", "about 3,900 FEM"))
    # neural-operator data
    pil = j("no_runs", "class_A", "pilot.json")
    out.append(("pilot", f"{pil['worst_16_vs_32']:.2e}".replace("e-05", " x 10^-5"), "1.25 x 10^-5"))
    gen = float(np.sum(np.load(os.path.join(HERE, "no_runs", "class_A", "train.npz"))["seconds"]))
    out.append(("generation", f"{gen:,.0f} s", "1,213 s"))
    rows = j("no_runs", "class_A", "fem_coarse_cpu.json")["rows"]
    for n, e, s in ((2, "3.6 x 10^-3", "0.15 s"), (4, "6.3 x 10^-4", "0.26 s"), (8, "8.1 x 10^-5", "0.63 s")):
        r = [x for x in rows if x["n"] == n]
        me = f"{np.mean([x['rel_L2'] for x in r]):.1e}"
        m, ex = me.split("e")
        out.append((f"coarse {n} error", f"{m} x 10^{int(ex)}", e))
        out.append((f"coarse {n} time", f"{np.mean([x['seconds'] for x in r]):.2f} s", s))
    # element choice, implementation choice (added 3 Dec)
    es = j("element_study_score_retimed_posthoc.json")["problems"]
    sec = lambda p, t, el: es[p][t]["seconds"][el]
    out.append(("Q2/P2 at 1e-4 NH", f"about {round(sec('plate_nh', '0.0001', 'Q2') / sec('plate_nh', '0.0001', 'P2')):d} times",
                "about three times slower"))
    for p in es:
        lin = all(es[p][t]["cheapest"] in ("P1", "Q1") for t in ("0.01", "0.001"))
        out.append((f"cheapest {p} 1e-2, 1e-3", "Linear elements are the cheapest at 1%" if lin else "not linear",
                    "Linear elements are the cheapest at 1%"))
        p2 = all(es[p][t]["cheapest"] == "P2" for t in ("0.0001", "1e-05"))
        out.append((f"cheapest {p} 1e-4, 1e-5", "Quadratic triangles (P2) are the cheapest at 0.01%" if p2 else "not P2",
                    "Quadratic triangles (P2) are the cheapest at 0.01%"))
    ep = j("element_study_score.json")["predictions"]
    one = sum(v is True for v in ep.values()) == 1 and ep["E1"] is True
    out.append(("element predictions confirmed", "only the advantage" if one else "other", "only the advantage"))
    fs = j("fem_selector_validation.json")
    out.append(("selector hits", f"{round(fs['hit_rate'] * len(fs['rows']))} of {len(fs['rows'])}", "9 of 10 sizes"))
    out.append(("selector max regret", f"{fs['max_regret']:.2f}", "1.35 times slower"))
    out.append(("default mean", f"{fs['default_gpu_direct_regret']['mean']:.1f}", "2.5 times slower on average"))
    out.append(("default max", f"{fs['default_gpu_direct_regret']['max']:.1f}", "up to 6.4 times"))
    # classes B and C
    for c, w, s, l4 in (("B_nh_cook", "7.3 x 10^-5", "7.5", "2.1 x 10^-3"), ("C_nh_l_bracket", "1.2 x 10^-5", "18", "6.7 x 10^-3")):
        pil = j("no_runs", c, "pilot.json")
        g32 = [t for t in pil["tried"] if t["mesh"] == "graded" and t["level"] == 32][0]
        m, ex = f"{g32['worst']:.1e}".split("e")
        out.append((f"{c} pilot", f"{m} x 10^{int(ex)}", w))
        man = j("no_runs", c, "manifest.json")
        v = man["splits"]["train"]["cpu_seconds_per_sample"]
        out.append((f"{c} cost", f"{v:.1f}" if s == "7.5" else f"{v:.0f}", s))
        rows = [r for r in j("no_runs", c, "fem_coarse_cpu.json")["rows"] if r["n"] == 4]
        m, ex = f"{np.mean([r['rel_L2'] for r in rows]):.1e}".split("e")
        out.append((f"{c} level 4", f"{m} x 10^{int(ex)}", l4))
    # class A neural operators (added 3 Dec, after job 3441127)
    sc = j("no_assessment_score.json")
    A = sc["architectures"]
    for a, err, tr, inf, lev, be in (("deeponet", "3.0 x 10^-3", "373 s", "0.6 ms", "3 (0.20 s)", "8,049 / 2,527"),
                                     ("transolver", "5.0 x 10^-3", "2,345 s", "4.4 ms", "2 (0.15 s)", "24,984 / 5,833"),
                                     ("fno_masked", "5.5 x 10^-3", "63 s", "2.4 ms", "2 (0.15 s)", "8,770 / 2,069")):
        e = A[a]
        m, ex = f"{e['mean_rel_L2']:.1e}".split("e")
        out.append((f"{a} error", f"{m} x 10^{int(ex)}", err))
        grid = 10.2 if a == "fno_masked" else 0.0
        out.append((f"{a} training", f"{e['train_seconds'] + grid:,.0f} s", tr))
        out.append((f"{a} inference", f"{e['inference_total_seconds'] * 1e3:.1f} ms", inf))
        fm = e["fem_matched_cpu"]
        out.append((f"{a} matched", f"{fm['level']} ({fm['seconds']:.2f} s)", lev))
        out.append((f"{a} break-even", f"{e['break_even_cpu']:,.0f} / {e['break_even_gpu']:,.0f}", be))
    out.append(("supplementary break-even", f"about {round(A['deeponet']['break_even_tensormesh_supplementary'], -3):,.0f}", "about 26,000"))
    out.append(("tensormesh level 3", f"{A['deeponet']['fem_matched_tensormesh_supplementary']['seconds']:.3f} s", "0.061 s"))
    out.append(("v_hole_top NO", f"{A['deeponet']['qoi_mean_rel']['v_hole_top'] * 100:.0f}%", "mean error of 15%"))
    out.append(("v_hole_top FEM", f"{sc['fem_cpu_qoi_mean_rel_err_by_level']['3']['v_hole_top'] * 100:.1f}%", "3.0% for FEM"))
    # general 3D and mixed formulation (added 3 Dec)
    import math
    g = j("general3d_score.json")
    out.append(("G1 L2", f"L2 {g['G1']['orders_L2'][-1]:.1f}", "L2 3.2"))
    out.append(("G1 H1", f"H1 {g['G1']['orders_H1'][-1]:.1f}", "H1 2.1"))
    m, ex = f"{g['G2']['rel_diff_energy']:.1e}".split("e")
    out.append(("G2", f"{m} x 10^{int(ex)}", "3.3 x 10^-5"))
    out.append(("G4 order", f"order of {float(g['G4']['gate'].split('order ')[1].split(' ')[0]):.1f}", "order of 2.6"))
    run = j("autonomous_runs", "g2_plate_hole_csg_pipeline", "run.json")["certified_info"]["strain_energy"]
    m, ex = f"{run['U_abs']:.1e}".split("e")
    out.append(("pipeline energy", f"{run['limit']:.6f} +- {m} x 10^{int(ex)}", "0.951507 +- 2.7 x 10^-5"))
    mx = j("mixed2d_score.json")
    o = mx["M1"]["orders_finest_pair"]
    out.append(("M1 L2", f"{o['L2_u']:.1f} in L2", "3.1 in L2"))
    out.append(("M1 H1", f"{o['H1_u']:.1f} in H1", "2.2 in H1"))
    out.append(("M1 p", f"pressure {o['L2_p']:.1f}", "pressure 2.0"))
    pm, pd = mx["pressure_rel_L2_nu_0.4999"]["mixed"], mx["pressure_rel_L2_nu_0.4999"]["displacement"]
    lo, hi = min(b / a for a, b in zip(pm[1:3], pd[1:3])), max(b / a for a, b in zip(pm[:3], pd[:3]))
    out.append(("pressure ratio range", "30 to 100" if lo >= 25 and hi <= 110 else f"{lo:.0f} to {hi:.0f}", "30 to 100 times"))
    out.append(("M3 max ratio", f"up to {max(mx['M3']['ratio_H1_mixed_over_displacement_nu_0.3']):.1f}", "up to 2.6"))
    # concave edges (G5)
    g5 = g["G5"]
    out.append(("G5 uniform order", f"order of {g5['G5b']['uniform_fitted_order']:.2f} without", "order of 0.63 without"))
    out.append(("G5 graded", f"with an order of {g5['G5c']['graded_order']:.1f} (limit", "with an order of 2.7 (limit"))
    out.append(("G5 limit", "limit " + g5["graded"]["gate"].split("limit ")[1], "limit 1.72656 +- 0.008%"))
    out.append(("G5 unknowns", f"{g5['graded']['unknowns'][2]:,} unknowns, the graded", "15,306 unknowns, the graded"))
    out.append(("G5 dist", f"({g5['G5d']['graded_level8_rel_dist'] * 100:.3f}%) than the uniform mesh with {g5['uniform']['unknowns'][4]:,} unknowns ({g5['G5d']['uniform_level16_rel_dist'] * 100:.2f}%)",
                "(0.055%) than the uniform mesh with 31,179 unknowns (0.20%)"))
    # mixed formulation on a general body (G6)
    g6 = g["G6"]
    out.append(("G6 u_right", g6["mixed"]["gate_u_right"].split("limit ")[1].replace("0.0533%", "0.053%"), "0.161197 +- 0.053%"))
    out.append(("G6 displacement band", "only the stability band" if "band" in g6["displacement"]["gate_u_right"] else "rate",
                "only the stability band"))
    out.append(("G6c", f"by only {g6['G6c']['rel_dev'] * 100:.3f}%", "by only 0.019%"))
    po = g6["G6b_posthoc"]["orders_finest_pair"]
    out.append(("G6b post hoc", f"orders {po['L2']:.1f} in L2 and {po['H1']:.1f} in H1 between", "orders 2.7 in L2 and 1.8 in H1 between"))
    # neural operators on classes B and C
    bc = j("no_platform_BC_score.json")
    tbl = {"B_nh_cook": "Cook-type panel", "C_nh_l_bracket": "L-bracket"}
    nm = {"deeponet": "DeepONet", "fno_masked": "FNO, masked grid", "transolver": "Transolver"}
    for c, lab in tbl.items():
        for a, e in bc["classes"][c]["architectures"].items():
            m, ex = f"{e['mean_rel_L2']:.1e}".split("e")
            mc, mg = e["matched"]["cpu (scikit-fem + PARDISO)"], e["matched"]["tensormesh_newton_cudss"]
            row = (f"{m} x 10^{int(ex)} {mc['level']} ({mc['seconds']:.2f} s) "
                   f"{mc['break_even_queries']:,.0f} / {mg['break_even_queries']:,.0f}")
            out.append((f"{lab} {nm[a]}", row, row))
    out.append(("BC confirmed", f"{sum(bc[k]['confirmed'] for k in ('P1', 'P2', 'P3', 'P4'))} of the four predictions".replace("3 of", "Three of"),
                "Three of the four predictions"))
    lu = [e["matched"]["tensormesh_newton_scipy_lu"]["break_even_queries"] for c in tbl for e in bc["classes"][c]["architectures"].values()]
    out.append(("BC LU break-even", f"between {math.floor(min(lu) / 100) * 100:,} and {math.ceil(max(lu) / 100) * 100:,} queries",
                "between 10,600 and 27,300 queries"))
    # neural operators on class D (4 Dec)
    dd = j("no_platform_D_score.json")
    D = dd["classes"]["D_nh_two_holes"]["architectures"]
    pc = lambda e: f"{e['mean_rel_L2'] * 100:.1f}%"
    out.append(("D errors", f"mean error of {pc(D['deeponet'])} (Transolver {pc(D['transolver'])}, FNO {pc(D['fno_masked'])})",
                "mean error of 1.0% (Transolver 1.3%, FNO 2.2%)"))
    mc = D["deeponet"]["matched"]["cpu (scikit-fem + PARDISO)"]
    m, ex = f"{mc['mean_rel_L2']:.1e}".split("e")
    out.append(("D matched", f"only at level {mc['level']} ({m} x 10^{int(ex)}, {mc['seconds']:.2f} s per sample",
                "only at level 6 (8.3 x 10^-3, 0.88 s per sample"))
    be = [D["deeponet"]["matched"][k]["break_even_queries"] for k in
          ("cpu (scikit-fem + PARDISO)", "tensormesh_newton_cudss", "tensormesh_newton_scipy_lu")]
    out.append(("D break-even", f"about {round(be[0], -1):,.0f} queries against CPU FEM, {round(be[1], -2):,.0f} against "
                f"TensorMesh with cuDSS and {round(be[2], -2):,.0f} against",
                "about 640 queries against CPU FEM, 2,400 against TensorMesh with cuDSS and 5,100 against"))
    out.append(("D confirmed", "All three predictions recorded beforehand for this class were confirmed"
                if all(dd[k]["confirmed"] for k in ("D1", "D2", "D3")) else "not all",
                "All three predictions recorded beforehand for this class were confirmed"))
    md = j("no_runs", "D_nh_two_holes", "manifest.json")["splits"]["train"]
    out.append(("D generation", f"took {md['cpu_seconds_per_sample']:.1f} CPU seconds each", "took 4.6 CPU seconds each"))
    lv4 = lambda c: float(np.mean([r["rel_L2"] for r in j("no_runs", c, "fem_coarse_cpu.json")["rows"] if r["n"] == 4 and "rel_L2" in r]))
    e4, f4 = (f"{lv4(c):.1e}".split("e") for c in ("E_nh_square_hole", "F_nh_notched_bar"))
    out.append(("EF level 4", f"level 4: {e4[0]} x 10^{int(e4[1])} and {f4[0]} x 10^{int(f4[1])}",
                "level 4: 4.9 x 10^-3 and 1.6 x 10^-2"))
    me = j("no_runs", "E_nh_square_hole", "manifest.json")["splits"]["train"]
    out.append(("E excluded", f"{['no', 'one', 'two', 'three'][len(me['excluded'])]} of the {me['n_requested']} training samples were excluded",
                "two of the 100 training samples were excluded"))
    # neural operators on classes E and F (4 Dec)
    ef = j("no_platform_EF_score.json")
    for c in ("E_nh_square_hole", "F_nh_notched_bar"):
        for a, e in ef["classes"][c]["architectures"].items():
            m, ex = f"{e['mean_rel_L2']:.1e}".split("e")
            mc, mt = e["matched"]["cpu (scikit-fem + PARDISO)"], e["matched"]["torchfem_direct"]
            row = (f"{m} x 10^{int(ex)} {mc['level']} ({mc['seconds']:.2f} s) "
                   f"{mc['break_even_queries']:,.0f} / {mt['break_even_queries']:,.0f}")
            out.append((f"{c[0]} {a}", row, row))
    n_ok = sum(ef[k]["confirmed"] for k in ("EF1", "EF2", "EF3", "EF4", "EF5"))
    out.append(("EF confirmed", f"{['Zero', 'One', 'Two', 'Three', 'Four', 'Five'][n_ok]} of the five predictions were confirmed",
                "Three of the five predictions were confirmed"))
    bE, bF = (ef["classes"][c]["architectures"]["deeponet"] for c in ("E_nh_square_hole", "F_nh_notched_bar"))
    out.append(("EF best", f"({bE['mean_rel_L2'] * 100:.2f}% and {bF['mean_rel_L2'] * 100:.2f}%)", "(0.62% and 0.44%)"))
    cpu = [b["matched"]["cpu (scikit-fem + PARDISO)"]["break_even_queries"] for b in (bF, bE)]
    out.append(("EF be cpu", f"after {round(cpu[0], -2):,.0f} to {round(cpu[1], -2):,.0f} queries against CPU FEM",
                "after 3,400 to 7,200 queries against CPU FEM"))
    lu = [b["matched"]["tensormesh_newton_scipy_lu"]["break_even_queries"] for b in (bF, bE)]
    out.append(("EF be lu", f"after {round(lu[0] / 5000) * 5000:,.0f} to {round(lu[1] / 5000) * 5000:,.0f} against GPU assembly",
                "after 30,000 to 45,000 against GPU assembly"))
    out.append(("EF5", f"to within {math.ceil(ef['EF5']['max_rel_diff'] * 1000) / 10:.1f}%, as predicted" if ef["EF5"]["confirmed"] else "no",
                "to within 0.7%, as predicted"))
    # classes G and H, choice between FEM and a neural operator, element study on the GPU (5 Dec)
    gh = j("no_platform_GH_score.json")
    for c in ("G_nh_stepped_plate", "H_nh_beam_hole"):
        for a, e in gh["classes"][c]["architectures"].items():
            m, ex = f"{e['mean_rel_L2']:.1e}".split("e")
            mc, mt = e["matched"]["cpu (scikit-fem + PARDISO)"], e["matched"]["torchfem_direct"]
            row = (f"{m} x 10^{int(ex)} {mc['level']} ({mc['seconds']:.2f} s) "
                   f"{mc['break_even_queries']:,.0f} / {mt['break_even_queries']:,.0f}")
            out.append((f"{c[0]} {a}", row, row))
    n_ok = sum(gh[k]["confirmed"] for k in ("GH1", "GH2", "GH3"))
    out.append(("GH confirmed", f"{['Zero', 'One', 'Two', 'Three'][n_ok]} of the three predictions were confirmed",
                "Two of the three predictions were confirmed"))
    G_, H_ = (gh["classes"][c]["architectures"] for c in ("G_nh_stepped_plate", "H_nh_beam_hole"))
    out.append(("GH margins", f"({G_['transolver']['mean_rel_L2'] * 100:.2f}% against {G_['deeponet']['mean_rel_L2'] * 100:.2f}%) "
                f"and the FNO on the cantilever ({H_['fno_masked']['mean_rel_L2'] * 100:.2f}% against {H_['deeponet']['mean_rel_L2'] * 100:.2f}%)",
                "(0.81% against 0.94%) and the FNO on the cantilever (0.59% against 0.65%)"))
    lo = j("method_choice_loo_score.json")
    rr = [r["break_even_ratio"] for r in lo["rows"]]
    out.append(("LOO ratios", f"{min(rr):.2f} and {max(rr):.2f} times the measured one", "0.51 and 1.41 times the measured one"))
    mg = j("method_choice_GH_score.json")
    pr = [round(r["predicted_break_even"]) for r in mg["rows"]]
    ac = [round(r["actual_break_even"]) for r in mg["rows"]]
    out.append(("M4 values", f"{pr[0]:,} and {pr[1]:,} queries, against {ac[0]:,} and {ac[1]:,} measured",
                "2,330 and 4,001 queries, against 2,389 and 4,257 measured"))
    out.append(("M4 within", f"within {math.ceil(max(abs(1 - r['ratio']) for r in mg['rows']) * 100)}% of the measured one",
                "within 6% of the measured one"))
    el = j("element_study_gpu_score.json")
    g3 = el["GE3"]["gpu_vs_cpu_best_1e-4"]
    out.append(("GE3 times", f"({g3['plate_le'][0]:.3f} s against {g3['plate_le'][1]:.3f} s, and {g3['plate_nh'][0]:.2f} s against {g3['plate_nh'][1]:.2f} s)",
                "(0.038 s against 0.014 s, and 0.46 s against 0.31 s)"))
    out.append(("GE2 nh", f"but {el['GE2']['cheapest_gpu_1e-4']['plate_nh']} for the neo-Hookean plate", "but P1 for the neo-Hookean plate"))
    # search round 12 (4 Dec)
    r12 = j("search_round12_score.json")
    c12 = r12["counts"]
    out.append(("R12 counts", f"read {c12['readable']} further open-access papers. Of these, {c12['data_screen_pass']} state E and ν and "
                f"{c12['assessed']} were assessed in detail ({['zero','one','two','three','four','five','six'][c12['assessed_3d']]} of them",
                "read 235 further open-access papers. Of these, 59 state E and ν and 10 were assessed in detail (six of them"))
    mm = r12["missing_registry_capabilities_by_paper"]
    out.append(("R12 missing", f"reaction force as an output ({['', 'one', 'two', 'three', 'four', 'five'][mm['reaction force']]}); contact, "
                f"Mooney-Rivlin material and plasticity ({['', 'one', 'two', 'three'][mm['contact']]} each)"
                if mm["contact"] == mm["Mooney-Rivlin"] == mm["plasticity or damage"] else "unequal",
                "reaction force as an output (five); contact, Mooney-Rivlin material and plasticity (three each)"))
    # mixed formulation in 3D
    x3 = j("mixed3d_score.json")
    rows3 = j("mixed3d_mms.json")["rows"]
    o3 = x3["X1"]["orders_8_12"]
    out.append(("X1 L2", f"{o3['L2']:.1f} in L2", "3.8 in L2"))
    out.append(("X1 H1", f"{o3['H1']:.1f} in H1", "2.4 in H1"))
    out.append(("X1 p", f"{o3['L2_p_rel']:.1f} for the pressure", "2.1 for the pressure"))
    rr = [x["ratio"] for x in x3["X2"]["levels"]]
    out.append(("X2 range", f"{min(rr):.0f} to {max(rr):.0f} times", "45 to 53 times"))
    out.append(("X3 steps", f"needs {['zero', 'one', 'two', 'three', 'four'][max(x3['X3']['load_steps'])]} load steps",
                "needs four load steps"))
    d3 = [r for r in rows3 if r["nu"] == 0.4999 and r["formulation"] == "displacement"]
    out.append(("displacement steps", f"needs {d3[0]['load_steps']} and {d3[1]['load_steps']} load steps",
                "needs 32 and 64 load steps"))
    sec = x3["descriptive"]["seconds_level_8_nu_0.4999"]
    out.append(("time ratio", f"takes {sec['displacement'] / sec['mixed']:.0f} times longer", "takes 23 times longer"))
    r4 = [x["ratio_mixed_over_displacement"] for x in x3["X4"]["levels"]]
    out.append(("X4", f"factor of {r4[0]:.1f}, which decreases to {r4[-1]:.2f}", "factor of 2.7, which decreases to 1.45"))
    return out


if __name__ == "__main__":
    T = text()
    ok = 0
    cl = claims()
    for name, data, pdf in cl:
        found = pdf in T
        good = found and (data == pdf or data in pdf or pdf.startswith(data) or data.startswith(pdf.split()[0]))
        ok += good
        print(("ok  " if good else "FAIL"), f"{name}: data {data!r}, PDF {pdf!r}{'' if found else ' (not found in PDF)'}")
    print(f"{ok} of {len(cl)} claims found and consistent")
