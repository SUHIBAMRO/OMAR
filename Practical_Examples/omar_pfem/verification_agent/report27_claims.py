"""Claims check of verification_workflow/Autonomous_Verification_Workflow_Update.pdf (update of 27-29 Nov): the
numbers are recomputed from the stored files and searched for in the PDF text.

    python -m omar_pfem.verification_agent.report27_claims
"""
import collections
import json
import os
import re
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
# 3 Dec: the update file is updated in place; the update of 27-29 Nov is checked in its sent copy
PDF = os.path.abspath(os.path.join(HERE, "..", "..", "..", "verification_workflow", "sent",
                                   "2026-11-30_Update_27-29_Nov_SENT.pdf"))
j = lambda *p: json.load(open(os.path.join(HERE, *p)))


def _ex(x, d=0):
    """5e-10 / 2.5e-6 style (no leading zero in the exponent)."""
    m, ex = f"{x:.{d}e}".split("e")
    return f"{m}e{int(ex)}"


def claims():
    """29 Nov: rewritten for the clean update of 27-29 November (Doc C3FWCqKa1SQSCF5pMjTYps);
    the earlier text and its claims are in git history."""
    import glob as _g
    c = []
    mms = j("apriori_comparison.json")["mms"]
    npass = sum(m["verdict"] == "PASS" for m in mms)
    nagree = sum(m["within_gate_tol_0.2"] for m in mms if m["verdict"] == "PASS")
    c.append(("MMS", f"all {npass} passing MMS checks" if nagree == npass else "?", "all 76 passing MMS checks"))
    v1 = collections.Counter(x["outcome"].split(":")[0].split(" (")[0]
                             for a in j("apriori_comparison.json")["runs"] for x in a.get("rows", []))
    c.append(("v1", f"{v1['agrees']} of {sum(v1.values())} comparisons agreed, {v1['slower than predicted']} "
              f"converged more slowly than predicted, and {v1['no measurable order']} showed no measurable order",
              "60 of 126 comparisons agreed, 56 converged more slowly than predicted, and 10 showed no measurable order"))
    v2 = collections.Counter(x["outcome"] for x in j("apriori_comparison_v2_posthoc.json")["rows"])
    c.append(("v2", f"{v2['agrees']} comparisons agree and {v2['slower than predicted: CONTRADICTION']} remain unexplained",
              "88 comparisons agree and 2 remain unexplained"))
    b = j("reentrant_score.json")["_rates_beta"]
    for k, t in (("U1", "0.277"), ("U2", "0.276"), ("G2_1.5", "0.41"), ("G1_2", "0.47"), ("G2_4", "0.96"), ("P", "0.59")):
        c.append((f"beta {k}", f"{b[k]:.{len(t) - 2}f}", t))
    res = j("reentrant_result.json")
    hp = max(res["HP"], key=lambda r: r["n_dof"])
    g4 = max(res["G2_4"], key=lambda r: r["n_dof"])
    ext = max(res["HP_posthoc_extension"], key=lambda r: r["n_dof"])
    c += [("hp finest", f"at {hp['n_dof']:,} unknowns the hp error was {_ex(hp['energy_error_rel'], 1)}",
           "at 10,922 unknowns the hp error was 2.0e-3"),
          ("g4 finest", f"graded Q2 reached {_ex(g4['energy_error_rel'], 1)} with {g4['n_dof']:,}",
           "graded Q2 reached 3.5e-4 with 99,330"),
          ("hp ext", f"reach {_ex(ext['energy_error_rel'], 1)} with {ext['n_dof']:,} unknowns",
           "reach 3.4e-4 with 31,682 unknowns")]
    r2 = j("reentrant_score.json")["R4_hp"]["evidence"]["R2"]
    c.append(("hp R2", f"R\u00b2 = {r2:.4f}", "R\u00b2 = 0.9993"))
    bp = j("benchmark_proposal_result.json")
    c.append(("proposal", f"the agent proposed {['', '', '', '', '', '', '', '', '', 'nine'][len(bp['result']['benchmarks'])]} "
              f"verification benchmarks. {'Four' if sum(bp['checks'].values()) == 4 else '?'} of five predictions held",
              "the agent proposed nine verification benchmarks. Four of five predictions held"))
    al = j("apriori_literature_result_attempt2_posthoc.json")
    qs = [x for p in al["read"] for x in p["results"]]
    c.append(("quotes", "All " + {7: "seven"}.get(sum(x["quote_found"] for x in qs), "?") + " quoted passages",
              "All seven quoted passages"))
    c.append(("lit agree", "its " + {5: "five"}.get(sum(x["agrees_0.1"] for x in al["comparison_energy_norm_only"]), "?")
              + " energy-norm predictions", "its five energy-norm predictions"))
    # Section 5: round 10 and the KINN plate
    r10 = json.load(open(sorted(_g.glob(os.path.join(HERE, "benchmark_search_runs", "round10_*.json")))[-1]))
    s10 = j("search_round10_score.json")
    c.append(("r10 five", "All five predictions of this search held" if s10["score"] == "5 of 5" else "?",
              "All five predictions of this search held"))
    c.append(("r10 counts", f"Of {len(r10['readable'])} papers it could read and had not seen before, "
              f"{len(r10['data_screen_pass'])} state", "Of 368 papers it could read and had not seen before, 68 state"))
    c.append(("r10 assessed", f"{len(r10['candidates'])} of these were assessed", "10 of these were assessed"))
    run = j("autonomous_runs", "OA_W4404468356", "run.json")
    kk = collections.Counter(st.get("kind") for st in run["steps"])
    c.append(("kinds", f"{kk['autonomous decision']} autonomous decisions and {kk['predefined procedure']} predefined "
              f"procedures, with {'no' if not run['human_points'] else '?'} human intervention",
              "6 autonomous decisions and 20 predefined procedures, with no human intervention"))
    m = run["mms"]
    c.append(("mms rates", f"{m['Q2']['rates']['L2']['observed']:.2f} and {m['Q2']['rates']['H1']['observed']:.2f} for Q2, "
              f"{m['P2']['rates']['L2']['observed']:.2f} and {m['P2']['rates']['H1']['observed']:.2f} for P2",
              "3.06 and 2.04 for Q2, 3.14 and 2.09 for P2"))
    lad = j("pipeline2d_runs", run["description"]["name"], "ladders.json")
    c.append(("max dof", f"up to {max(r['n_dof'] for r in lad['Q2 uniform']):,} unknowns for Q2",
              "up to 955,602 unknowns for Q2"))
    ci = run["certified_info"]
    pk = ci["peak_von_mises"]
    c += [("peak", f"{pk['limit']:.1f} MPa {pk['U_abs']:.1f} MPa ({100 * pk['U']:.2f}%)", "358.2 MPa 0.4 MPa (0.11%)"),
          ("peak caption", f"{pk['limit']:.1f} \u00b1 {pk['U_abs']:.1f} MPa.", "358.2 \u00b1 0.4 MPa."),
          ("energy", f"{ci['strain_energy']['limit']:.3f} N\u00b7mm {_ex(ci['strain_energy']['U'])} relative",
           "2354.666 N\u00b7mm 5e-10 relative"),
          ("u corner", f"{ci['u_right_bottom']['limit']:.5f} mm {_ex(ci['u_right_bottom']['U'])} relative",
           "2.75514 mm 1e-8 relative"),
          ("v hole", f"{ci['v_hole_top']['limit']:.6f} mm {_ex(ci['v_hole_top']['U'], 1)} relative (earlier estimate retained)"
           if ci["v_hole_top"].get("limitation") else "?", "-0.750186 mm 2.5e-6 relative (earlier estimate retained)"),
          ("u hole", f"{ci['u_hole_right']['limit']:.5f} mm {_ex(ci['u_hole_right']['U'], 1)} relative (earlier estimate retained)"
           if ci["u_hole_right"].get("limitation") else "?", "1.81166 mm 3.3e-6 relative (earlier estimate retained)")]
    # Section 7: 3D neo-Hookean plate
    nh = j("autonomous_runs", "nh_plate_hole_3d_pe", "run.json")["certified_info"]
    c += [("nh energy", f"({nh['strain_energy']['limit']:.6f}, U = {_ex(nh['strain_energy']['U'], 1)} relative)",
           "(0.951497, U = 2.2e-7 relative)"),
          ("nh u", f"({nh['u_right']['limit']:.6f}, U = {_ex(nh['u_right']['U'], 1)} relative)",
           "(0.194095, U = 6.8e-7 relative)")]
    job = j("cluster_jobs", "ladder_nh_plate_hole_3d_pe_P232_result.json")["rows"]["P2 uniform"][0]
    c.append(("job", f"(n = {job['n']}, {job['n_dof']:,} unknowns, {job['wall_clock_s'] / 60:.0f} minutes)",
              "(n = 32, 712,701 unknowns, 41 minutes)"))
    ph = j("experiments", "nh_plate_hole_3d_pe", "POSTHOC_2026-11-28_drop_coarsest_P2.json")["posthoc_answer"]
    c.append(("posthoc", f"within {100 * ph['gap_rel']:.2f}%, inside the combined uncertainty of {ph['allowed'].split('= ')[1]}",
              "within 0.03%, inside the combined uncertainty of 0.066%"))
    # Section 8: the recording correction
    e = ci["peak_von_mises"]["earlier_record"]
    c.append(("corr kinn", f"{e['limit']:.1f} \u00b1 {e['U_abs']:.1f} MPa instead of {pk['limit']:.1f} \u00b1 {pk['U_abs']:.1f} MPa",
              "357.3 \u00b1 1.1 MPa instead of 358.2 \u00b1 0.4 MPa"))
    pq = j("autonomous_runs", "plate_hole_quarter", "run.json")["certified_info"]["peak_von_mises"]
    pe = pq["earlier_record"]
    c.append(("corr plate", f"{pe['limit']:.4f} \u00b1 {pe['U_abs']:.4f} instead of {pq['limit']:.4f} \u00b1 {pq['U_abs']:.4f}",
              "3.0757 \u00b1 0.0136 instead of 3.0865 \u00b1 0.0104"))
    ok = all(abs(x["earlier_record"]["limit"] - x["limit"]) <= x["earlier_record"]["U_abs"] for x in (pk, pq))
    c.append(("intervals", "the earlier interval contains the later value" if ok else "?",
              "the earlier interval contains the later value"))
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
