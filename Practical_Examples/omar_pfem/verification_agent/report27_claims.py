"""Claims check of verification_workflow/Autonomous_Verification_Workflow_Update.pdf (the update of 27 Nov, moved 29 Nov): the
numbers are recomputed from the stored files and searched for in the PDF text.

    python -m omar_pfem.verification_agent.report27_claims
"""
import collections
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.abspath(os.path.join(HERE, "..", "..", "..", "verification_workflow",
                                   "Autonomous_Verification_Workflow_Update.pdf"))
j = lambda *p: json.load(open(os.path.join(HERE, *p)))


def _e(x):
    """2.0e-3 style."""
    m, ex = f"{x:.1e}".split("e")
    return f"{m}e{int(ex)}"


def claims():
    c = []
    mms = j("apriori_comparison.json")["mms"]
    npass = sum(m["verdict"] == "PASS" for m in mms)
    c.append(("MMS agree", f"{sum(m['within_gate_tol_0.2'] for m in mms if m['verdict'] == 'PASS')} of {npass}", "76 of 76"))
    v1 = collections.Counter(x["outcome"].split(":")[0].split(" (")[0]
                             for a in j("apriori_comparison.json")["runs"] for x in a.get("rows", []))
    c.append(("v1 counts", f"Of {sum(v1.values())} comparisons on the stored runs, {v1['agrees']} agree, "
              f"{v1['slower than predicted']} are slower than predicted and {v1['no measurable order']} have",
              "Of 126 comparisons on the stored runs, 60 agree, 56 are slower than predicted and 10 have"))
    v2 = collections.Counter(x["outcome"] for x in j("apriori_comparison_v2_posthoc.json")["rows"])
    c.append(("v2 counts", f"{v2['agrees']} comparisons agree, {v2['no a-priori prediction']} fall",
              "88 comparisons agree, 22 fall"))
    c.append(("v2 open", str(v2["slower than predicted: CONTRADICTION"]) + " remain unexplained", "2 remain unexplained"))
    b = j("reentrant_score.json")["_rates_beta"]
    for k, s in (("U1", "0.277"), ("U2", "0.276"), ("G2_1.5", "0.41"), ("G1_2", "0.47"), ("G2_4", "0.96"), ("P", "0.59")):
        c.append((f"beta {k}", f"{b[k]:.{len(s) - 2}f}", s))
    res = j("reentrant_result.json")
    hp = max(res["HP"], key=lambda r: r["n_dof"])
    g4 = max(res["G2_4"], key=lambda r: r["n_dof"])
    ext = max(res["HP_posthoc_extension"], key=lambda r: r["n_dof"])
    c += [("hp finest", f"With {hp['n_dof']:,} unknowns hp reached {_e(hp['energy_error_rel'])}", "With 10,922 unknowns hp reached 2.0e-3"),
          ("g4 finest", f"reached {_e(g4['energy_error_rel'])} with {g4['n_dof']:,}", "reached 3.5e-4 with 99,330"),
          ("hp ext", f"reach {_e(ext['energy_error_rel'])} with {ext['n_dof']:,} unknowns", "reach 3.4e-4 with 31,682 unknowns")]
    r2 = j("reentrant_score.json")["R4_hp"]["evidence"]["R2"]
    c.append(("hp R2", f"R² = {r2:.4f}", "R² = 0.9993"))
    ck = j("autonomous_runs", "1911.08728", "run.json")["certified_info"]["v_q"]
    c.append(("v_Q", f"{ck['limit']:.4f} ± {ck['U_abs']:.4f}", "21.5141 ± 0.0133"))
    s3 = j("literature_round3_score.json")
    c.append(("round 3", "4/5" if sum(v["confirmed"] is True for v in s3["predictions"].values()) == 4 else "?", "4/5"))
    bs = j("benchmark_search_score.json")
    gaps = dict(bs["v2_posthoc"]["missing_capabilities_by_paper"])
    c.append(("gap 3D definition", str(gaps["3D problem definition from a paper"]), "4"))
    c.append(("gap curved", str(gaps["curved outer boundary"]), "3"))
    first = j(bs["run"])
    c.append(("bench cost", f"USD {first['llm_cost_usd']:.2f}", "USD 0.61"))
    c.append(("bench v2 cost", f"USD {bs['v2_posthoc']['cost_usd']:.2f}", "USD 0.77"))
    # Section 6 (added 27 Nov evening)
    bp = j("benchmark_proposal_result.json")
    c.append(("proposal score", "Four of five predictions held", "Four of five predictions held") if sum(bp['checks'].values()) == 4 else ("proposal score", "?", "Four of five predictions held"))
    al = j("apriori_literature_result_attempt2_posthoc.json")
    res = [x for p in al["read"] for x in p["results"]]
    c.append(("quotes", "all " + {5: "five", 7: "seven"}.get(sum(x['quote_found'] for x in res), "?") + " quotes", "all seven quotes"))
    rows = al["comparison_energy_norm_only"]
    c.append(("lit agree", "its " + {5: "five", 7: "seven"}.get(sum(x['agrees_0.1'] for x in rows), "?") + " energy-norm predictions", "its five energy-norm predictions"))
    oa = j("autonomous_runs", "OA_W2991184399", "run.json")["certified_info"]["v_q"]
    c.append(("v_Q reproduced", f"reproduced v_Q = {oa['limit']:.4f} \u00b1 {oa['U_abs']:.4f}", "reproduced v_Q = 21.5141 \u00b1 0.0133"))
    cost = (bp["llm_cost_usd"] + j("apriori_literature_score.json")["attempt1"]["cost_usd"] + al["llm_cost_usd"]
            + j("search_round5_score.json")["cost_usd"] + j("search_round6_score.json")["cost_usd"]
            + j("search_round7_score.json")["cost_usd"])
    c.append(("section 6 cost", f"USD {cost:.2f}", "USD 2.33"))
    # 28 Nov: cluster job 3422051 (P2 n = 32) and the post hoc note
    ph = json.load(open(os.path.join(HERE, "experiments", "nh_plate_hole_3d_pe",
                                     "POSTHOC_2026-11-28_drop_coarsest_P2.json")))
    c.append(("NH v_hole_top post hoc gap", f"gap {100 * ph['posthoc_answer']['gap_rel']:.2f}%", "gap 0.03%"))
    nh = json.load(open(os.path.join(HERE, "autonomous_runs", "nh_plate_hole_3d_pe", "run.json")))
    c.append(("NH v_hole_top unverified", "remains numerically unverified after job 3422051"
              if "v_hole_top" in nh["final"]["open"] and 32 in nh["p2_levels"] else "?",
              "remains numerically unverified after job 3422051"))
    # 29 Nov: search rounds 8 and 9 and the post hoc carry
    import glob as _g
    r8 = json.load(open(sorted(_g.glob(os.path.join(HERE, "benchmark_search_runs", "round8_*.json")))[-1]))
    r9 = json.load(open(sorted(_g.glob(os.path.join(HERE, "benchmark_search_runs", "round9_*.json")))[-1]))
    c.append(("r8/r9 readable", f"{len(r8['readable'])} and {len(r9['readable'])} unseen papers were readable",
              "23 and 86 unseen papers were readable"))
    c.append(("r8/r9 assessed", f"{len(r8['candidates'])} and {len(r9['candidates'])} were assessed",
              "15 and 10 were assessed"))
    c.append(("r8/r9 cost", f"USD {r8['llm_cost_usd']:.2f} and {r9['llm_cost_usd']:.2f}", "USD 0.97 and 0.98"))
    pc = json.load(open(os.path.join(HERE, "posthoc_round9_carry_result.json")))
    vq = pc["numerically_verified"]["v_q"]
    c.append(("post hoc v_Q", f"v_Q = {vq['limit']:.3f} \u00b1 {vq['U_abs']:.3f}", "v_Q = 23.962 \u00b1 0.008"))
    c.append(("post hoc cost", f"(USD {pc['llm_cost_usd']:.2f})", "(USD 0.33)"))
    c.append(("post hoc no person", "no human intervention in the run" if pc["human_interventions_in_the_run"] == 0
              else "?", "no human intervention in the run"))
    cl = json.load(open(os.path.join(HERE, "autonomous_runs", "cook_linear", "run.json")))
    same = abs(cl["certified_info"]["v_C"]["limit"] - vq["limit"]) < 1e-12
    c.append(("post hoc same digits", "(the same digits)" if same else "?", "(the same digits)"))
    # 29 Nov: round 10
    r10 = json.load(open(sorted(_g.glob(os.path.join(HERE, "benchmark_search_runs", "round10_*.json")))[-1]))
    s10 = json.load(open(os.path.join(HERE, "search_round10_score.json")))
    c.append(("r10 read", f"read {len(r10['readable'])} unseen papers, kept {len(r10['data_screen_pass'])}",
              "read 368 unseen papers, kept 68"))
    c.append(("r10 assessed", f"assessed {len(r10['candidates'])} and carried one", "assessed 10 and carried one"))
    run10 = json.load(open(os.path.join(HERE, "autonomous_runs", "OA_W4404468356", "run.json")))
    kk = collections.Counter(st.get("kind") for st in run10["steps"])
    c.append(("r10 kinds", f"({kk['autonomous decision']} autonomous decisions, {kk['predefined procedure']} predefined procedures)",
              "(6 autonomous decisions, 20 predefined procedures)"))
    pk = run10["certified_info"]["peak_von_mises"]
    c.append(("r10 peak", f"({pk['limit']:.1f} \u00b1 {pk['U_abs']:.1f} MPa)", "(357.3 \u00b1 1.1 MPa)"))
    c.append(("r10 score", f"({s10['score'].split()[0]}/{s10['score'].split()[-1]}; USD {r10['llm_cost_usd']:.2f})",
              "(5/5; USD 1.41)"))
    c.append(("r10 no person", "no human intervention" if not run10["human_points"] else "?", "no human intervention"))
    return c


def main():
    flat = re.sub(r"\s+", " ", subprocess.run(["pdftotext", PDF, "-"], capture_output=True,
                                             text=True).stdout).replace("−", "-")
    bad = 0
    for name, computed, printed in claims():
        ok = computed == printed and printed in flat
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {name}: data {computed!r}"
              + ("" if printed in flat else f" (PDF text {printed!r} not found)"))
    n = len(claims())
    print(f"{n - bad} of {n} claims found and consistent")
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
