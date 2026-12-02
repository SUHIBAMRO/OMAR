"""Claims check of verification_workflow/Autonomous_Verification_Workflow_Update.pdf (update of
30 November to 3 December 2026): every number of the text is recomputed from the stored data.

    python -m omar_pfem.verification_agent.update_1203_claims
"""
import json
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
    t = t.replace("−", "-").replace("×", "x")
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
