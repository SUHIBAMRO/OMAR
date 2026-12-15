"""Builds the LaTeX rows of the seven-case PINO/DDNO/FEM table from the verbatim job output
(revision_results/pidd_2026-12-15_compact.txt) and the existing B3 results (common.json, results_*.json).
Bold: the better of PINO and DDNO where the pre-registered paired Wilcoxon test gives p < 0.05 (2D only)."""
import json
import os
import re

HERE = os.path.join(os.path.dirname(__file__), "revision_results")
CASES = [("B1", "neo_hookean", "NH"), ("B1", "mooney_rivlin", "MR"), ("B1", "arruda_boyce", "AB"),
         ("B2", "neo_hookean", "NH"), ("B2", "mooney_rivlin", "MR"), ("B2", "arruda_boyce", "AB")]
Q = ["L2_rel", "H1_semi_rel", "energy_rel", "P_field_rel_L2", "P_peak_rel_err", "cauchy_region_avg_rel_err",
     "cauchy_region_p99_rel_err"]
FEM_MS = {"B1_neo_hookean": (291.7, 18.0), "B1_mooney_rivlin": (330.6, 20.5), "B1_arruda_boyce": (427.8, 26.1),
          "B2_neo_hookean": (412.7, 25.5), "B2_mooney_rivlin": (444.9, 28.1), "B2_arruda_boyce": (532.7, 33.8)}
INF_MS = {"B1_neo_hookean": 4.586, "B1_mooney_rivlin": 4.693, "B1_arruda_boyce": 4.745,
          "B2_neo_hookean": 4.809, "B2_mooney_rivlin": 4.908, "B2_arruda_boyce": 4.984}


def parse():
    txt = open(os.path.join(HERE, "pidd_2026-12-15_compact.txt")).read()
    out = {}
    for block in txt.split("## ")[1:]:
        case = block.split(" |")[0].strip()
        rows = {}
        for line in block.splitlines():
            m = re.match(r"\s+(\w+)\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+([\d.]+)%\s+(\S+) p=(\S+)", line)
            if m:
                rows[m.group(1)] = dict(FEM=float(m.group(2)), PI=float(m.group(3)), DDadam=float(m.group(4)),
                                        DD=float(m.group(5)), tag=m.group(6), p=float(m.group(7)))
        out[case] = rows
    return out


def cell(r, who):
    v = f"{r[who]:.2f}"
    win = {"PI": "PI", "DD": "DD"}.get(r["tag"])
    return f"\\textbf{{{v}}}" if win == who else v


def main():
    d = parse()
    lines = []
    for g, m, short in CASES:
        r = d[f"{g}_{m}"]
        react = ["reaction_resultant_rel_err"] if g == "B1" else ["reaction_resultant_rel_err_edge0",
                                                                  "reaction_resultant_rel_err_edge1"]
        one, par = FEM_MS[f"{g}_{m}"]
        for who, lab, t in [("FEM", "FEM", f"{one:.0f} / {par:.1f}"), ("PI", "PINO", f"{INF_MS[g + '_' + m]:.2f}"),
                            ("DD", "DDNO", "same")]:
            vals = [(f"{r[q][who]:.2f}" if who == "FEM" else cell(r[q], who)) for q in Q]
            rv = "/".join((f"{r[q][who]:.2f}" if who == "FEM" else cell(r[q], who)) for q in react)
            head = f"{g}$\\times${short}" if who == "FEM" else ""
            lines.append(f"{head} & {lab} & " + " & ".join(vals) + f" & {rv} & {t} \\\\")
        lines.append("\\addlinespace")
    c = json.load(open(os.path.join(HERE, "common.json")))["fem_tables"]["fem6840_vs_fine"]
    pi = json.load(open(os.path.join(HERE, "results_pi_baseline.json")))["r47_production_mesh"]["fine"]
    dd = json.load(open(os.path.join(HERE, "results_item_4_dd_rel_l2_n_200_break_even_baseline.json")))[
        "r47_production_mesh"]["fine"]
    k = ["mean_disp_rel_l2_vs_950400", "mean_H1_seminorm_rel_vs_950400", "mean_energy_rel_vs_950400"]
    # B3 stress, production-mesh configuration, against the 950,400-element reference, same 10 samples:
    # von Mises at the lower/upper groove shoulder (shoulder_check, "vm", "<label> on 6,840") and the
    # element-averaged von Mises over the whole body (shoulder_elementwise, "EW <label> transfer fine", "body avg").
    sc = open(os.path.join(HERE, "shoulder_check_2026-12-07_compact.txt")).read()
    ew = open(os.path.join(HERE, "shoulder_elementwise_2026-12-08_compact.txt")).read()

    def b3_stress(sc_label, ew_label):
        line = [l for l in sc.splitlines() if l.startswith("SC vs FEM 950,400 ::") and f":: {sc_label} ::" in l][0]
        lo = re.search(r"shoulder_low .*? vm ([\d.]+)", line).group(1)
        hi = re.search(r"shoulder_high .*? vm ([\d.]+)", line).group(1)
        body = re.search(rf"EW {re.escape(ew_label)} transfer fine ::.*body avg ([\d.]+)", ew).group(1)
        return f"{float(body):.2f}$^{{\\ddagger}}$", f"{float(lo):.1f}/{float(hi):.1f}$^{{\\dagger}}$"

    stress = {"FEM": b3_stress("FEM 6,840", "FEM 6,840"), "PINO": b3_stress("PI on 6,840", "PI"),
              "DDNO": b3_stress("DD200 on 6,840", "DD200")}
    for src, lab, head, t in [(c, "FEM", "B3", "2{,}666"), (pi, "PINO", "", "8.97"), (dd, "DDNO", "", "same")]:
        vals = [f"{src[x] * 100:.2f}" for x in k]
        body, sh = stress[lab]
        lines.append(f"{head} & {lab} & " + " & ".join(vals) + f" & {body} & -- & {sh} & -- & "
                     + f"{src['mean_reaction_moment_y_rel_vs_950400'] * 100:.2f} & {t} \\\\")
    print("\n".join(lines))
    s3 = re.findall(r"S3 H1 N=101 vs 201 / FEM21 vs 201: (.*)", open(os.path.join(HERE, "pidd_2026-12-15_compact.txt")).read())
    ratios = [float(b) / float(a) for line in s3 for a, b in (x.split("/") for x in line.split())]
    print(f"% S3 ratio FEM21/N101 (H1 vs N=201): {min(ratios):.2f}-{max(ratios):.2f}")


if __name__ == "__main__":
    main()
