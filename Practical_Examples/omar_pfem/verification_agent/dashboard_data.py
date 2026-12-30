"""Data files of the agent dashboard (30 Dec 2026), made only from stored, checked results:

  predictions_by_study.csv   the paper's Appendix A table (every row checked by paper/platform_paper/audit_numbers.py)
  nb_learning.csv            round NB: median test errors and costs per model and training-set size (nb_score.json)
  nb_breakeven.csv           round NB: per-class break-even of Transolver-FiLM at n = 100 and 1,000 (nb_score.json)
  nb_predictions.csv         round NB: the 11 pre-registered predictions, prediction and verdict (nb_score.json)
  nb_memory.csv              round NB: the memory's choice of mesh level on 4,082 new classes, miss rate and extra cost per
                             quantity, target and agent (knowledge_experiment_nb.json)

    python -m omar_pfem.verification_agent.dashboard_data      -> writes verification_agent/dashboard/*.csv; each file
                                                                  is written only after its own checks pass

Checks (the script stops at the first one that fails):
  - read from the paper (main.tex) and compared, rounded as written there: the Total row of Appendix A (the sum of its
    rows); round NB's medians (DeepONet L2 at 100, 250, 500, 1,000 samples and H1 at 100 and 1,000; Transolver-FiLM L2
    at 100 and 1,000 and H1 at 1,000), class counts (400, 200), Transolver-FiLM's training and generation times, the
    break-even (grew in all classes, the two medians, also where the abstract and the conclusions repeat them, the
    upper bounds at 1,000 samples), the column "4,082 classes (48,984)" of the memory table (misses of the four agents,
    mean cost regret of two) and the abstract's "4.9% of 48,984 decisions on 4,082 further verified classes";
  - against the stored files: the memory's overall misses against nb_score.json (NBK2, NBK4, NBK5), and its overall
    misses, mean extra cost and feasible count against the summary stored in knowledge_experiment_nb.json;
  - pinned at their 30 Dec values, typed in this file: the totals 243/165/74/4 (also written in the report and the
    email draft, which this script does not read), the 23 upper bounds at 100 samples and the median growth 9.9 of the
    break-even (written in none of the paper, report or email draft), 2,412 misses, 22,624 feasible decisions, and
    10 of 11 predictions confirmed.
"""
import csv
import json
import os
import re
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "dashboard")
PAPER = os.path.abspath(os.path.join(HERE, "..", "..", "..", "paper", "platform_paper", "main.tex"))


def _write(name, header, rows):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print("wrote", os.path.join("dashboard", name), len(rows), "rows")


def _paper(pattern):
    """For the checks only: the numbers of one sentence of the paper (main.tex, white space joined), as strings written
    there. Stops if the sentence is not found, so a changed paper is noticed and the check is looked at again."""
    m = re.search(pattern, " ".join(open(PAPER).read().split()))
    assert m, "not found in main.tex: " + pattern
    return list(m.groups())


def _as_written(v, s):
    """For the checks only: v rounded to the decimals of s equals s, a number as written in the paper."""
    s = s.replace(",", "")
    return f"{v:.{len(s.split('.')[1]) if '.' in s else 0}f}" == s


def predictions_by_study():
    tex = open(PAPER).read()
    a = tex.index("Study & Predictions & Confirmed & Refuted & Inconclusive")
    b = tex.index("Total &", a)
    rows = []
    for line in tex[a:b].splitlines()[1:]:
        m = re.match(r"^(.+?) & (\d+) & (\d+) & (\d+) & (\d+) \\\\", line.strip())
        if m:
            name = m.group(1)
            r = re.search(r"\(round ([A-Z0-9\-]+)\)", name)
            rows.append([len(rows) + 1, name, r.group(1) if r else ""] + [int(m.group(i)) for i in range(2, 6)])
    tot = re.match(r"Total & (\d+) & (\d+) & (\d+) & (\d+)", tex[b:b + 60]).groups()
    sums = [sum(r[i] for r in rows) for i in range(3, 7)]
    assert sums == [int(t) for t in tot], (sums, tot)
    assert all(r[3] == r[4] + r[5] + r[6] for r in rows)
    # pinned: the totals of 30 Dec, as written in the report and the email draft (typed here; the paper's row is read above)
    assert sums == [243, 165, 74, 4], sums
    _write("predictions_by_study.csv", ["order", "study", "round", "predictions", "confirmed", "refuted", "inconclusive"], rows)
    return rows


def nb():
    d = json.load(open(os.path.join(HERE, "nb_score.json")))
    P = d["per_class"]
    L = []
    for model, ns in (("DeepONet", ("100", "250", "500", "1000")), ("Transolver-FiLM", ("100", "1000"))):
        key = "deeponet" if model == "DeepONet" else "transolver_film"
        for n in ns:
            R = [c[key][n] for c in P.values() if key in c and n in c[key]]
            L.append([model, int(n), len(R),
                      round(100 * st.median(r["test200_L2"] for r in R), 4),
                      round(100 * st.median(r["test200_H1"] for r in R), 4),
                      round(st.median(r["train_s"] for r in R) / 3600, 3),
                      round(max(r["train_s"] for r in R) / 3600, 3),
                      round(st.median(r["generation_s"] for r in R) / 3600, 3)])
    D = {(r[0], r[1]): r for r in L}
    # read from the paper (main.tex, abstract and paragraph "More data (round NB)"), compared rounded as written there
    w = _paper(r"DeepONet fell from ([\d.]+)\\% to ([\d.]+)\\%, ([\d.]+)\\% and ([\d.]+)\\%, and its \$H\^1\$ error "
               r"from ([\d.]+)\\% to ([\d.]+)\\%")
    assert all(map(_as_written, [D[("DeepONet", n)][3] for n in (100, 250, 500, 1000)]
                   + [D[("DeepONet", 100)][4], D[("DeepONet", 1000)][4]], w)), w
    w = _paper(r"Transolver-FiLM reached ([\d.]+)\\% in \$L\^2\$ and ([\d.]+)\\% in \$H\^1\$")
    assert _as_written(D[("Transolver-FiLM", 1000)][3], w[0]) and _as_written(D[("Transolver-FiLM", 1000)][4], w[1]), w
    w = _paper(r"median displacement error from ([\d.]+)\\% to ([\d.]+)\\% but raised its median break-even")
    assert _as_written(D[("Transolver-FiLM", 100)][3], w[0]) and _as_written(D[("Transolver-FiLM", 1000)][3], w[1]), w
    w = _paper(r"DeepONet was trained on (\d+) verified generated classes with the first 100, 250, 500 and 1,000 of "
               r"1,000 training samples, and Transolver-FiLM on (\d+) of them")
    assert [D[("DeepONet", 100)][2], D[("Transolver-FiLM", 1000)][2]] == [int(x) for x in w], w
    w = _paper(r"Transolver-FiLM took a median of ([\d.]+)\\,h to train \(at most ([\d.]+)\\,h\) and its data a "
               r"further ([\d.]+)\\,h to generate")
    assert all(map(_as_written, D[("Transolver-FiLM", 1000)][5:8], w)), w
    _write("nb_learning.csv", ["model", "n_train", "classes", "median_L2_pct", "median_H1_pct", "median_train_h",
                               "max_train_h", "median_generation_h"], L)
    B = []
    for cls, c in sorted(P.items()):
        if "transolver_film" not in c:
            continue
        q100, q1000 = c["transolver_film"]["100"]["qoi"]["rel_L2"], c["transolver_film"]["1000"]["qoi"]["rel_L2"]
        B.append([cls, round(q100["break_even_batch1"]), round(q1000["break_even_batch1"]),
                  "yes" if q100["upper_bound"] else "no", "yes" if q1000["upper_bound"] else "no",
                  round(q1000["break_even_batch1"] / q100["break_even_batch1"], 3)])
    assert len(B) == 200
    # read from the paper (main.tex, paragraph "More data (round NB)"): grew in all classes, the medians, the upper bounds
    w = _paper(r"grew in all (\d+) classes, from a median of ([\d,]+) to ([\d,]+) queries")
    assert all(b[2] > b[1] for b in B) and len(B) == int(w[0]), w
    assert _as_written(st.median(b[1] for b in B), w[1]) and _as_written(st.median(b[2] for b in B), w[2]), w
    for pat in (r"raised its median break-even from ([\d,]+) to ([\d,]+) queries",          # abstract
                r"raised their break-even about ten times, to a median of ()([\d,]+) queries"):  # conclusions
        w = _paper(pat)
        assert (w[0] == "" or _as_written(st.median(b[1] for b in B), w[0])) and _as_written(st.median(b[2] for b in B), w[1]), w
    w = _paper(r"For (\d+) of the (\d+) classes no finite-element level up to 8 was as accurate as the 1,000-sample operator")
    assert [sum(b[4] == "yes" for b in B), len(B)] == [int(x) for x in w], w
    # pinned at their 30 Dec values (written in none of the paper, report or email draft): upper bounds at 100 samples,
    # median growth of the break-even
    assert sum(b[3] == "yes" for b in B) == 23
    assert round(st.median(b[5] for b in B), 1) == 9.9
    _write("nb_breakeven.csv", ["class", "break_even_n100", "break_even_n1000", "upper_bound_n100", "upper_bound_n1000",
                                "ratio"], B)
    H = d["hypotheses"]
    T = [[k.split("_")[0], k, "true" if v["prediction"] else "false", v["verdict"].lower(),
          "confirmed" if v["prediction_confirmed"] else "refuted"] for k, v in H.items()]
    assert sum(t[4] == "confirmed" for t in T) == 10 and len(T) == 11
    _write("nb_predictions.csv", ["id", "hypothesis", "predicted", "observed", "outcome"], T)


AGENTS = (("improved_growing", "Improved memory, learning as it goes"), ("improved_frozen", "Improved memory, frozen"),
          ("original_growing", "First memory rule"), ("default", "Always level 8"))


def nb_memory():
    import numpy as np
    E = json.load(open(os.path.join(HERE, "knowledge_experiment_nb.json")))
    R = E["rows"]
    out = []
    keys = sorted({(r["qoi"], r["target"]) for r in R}, key=lambda k: (["rel_L2", "rel_H1", "energy", "stress_L2"].index(k[0]), -k[1]))
    for q, tg in keys + [("all", None)]:
        rr = [r for r in R if (q == "all" or (r["qoi"] == q and r["target"] == tg))]
        for a, label in AGENTS:
            miss = sum(bool(r[a + "_miss"]) for r in rr)
            reg = [r[a + "_regret"] for r in rr if r[a + "_regret"] is not None]
            out.append([q, "" if tg is None else tg, a, label, len(rr), miss, round(100 * miss / len(rr), 2),
                        sum(r["oracle"] is not None for r in rr), round(float(np.mean(reg)), 3) if reg else ""])
    A = {r[2]: r for r in out if r[0] == "all"}
    S = json.load(open(os.path.join(HERE, "nb_score.json")))["hypotheses"]
    assert A["improved_growing"][4] == 48984 and A["improved_growing"][5] == 2412
    assert abs(A["improved_growing"][5] / 48984 - S["NBK2_misses"]["value"]) < 1e-15
    assert abs(A["improved_frozen"][5] / 48984 - S["NBK4_growing_vs_frozen"]["frozen"]) < 1e-15
    assert abs(A["original_growing"][5] / 48984 - S["NBK5_original"]["value"]) < 1e-15
    for a, _ in AGENTS:                                          # the summary stored with the experiment
        assert abs(A[a][5] / 48984 - E[a]["all"]["miss_rate"]) < 1e-15
        assert abs(A[a][8] - round(E[a]["all"]["mean_regret"], 3)) < 1e-12
    assert A["improved_growing"][7] == E["feasible"] == 22624
    # read from the paper (main.tex, table "Missed decisions of the agents", column "4,082 classes (48,984)")
    w = _paper(r"& ([\d,]+) classes \(([\d,]+)\) \\\\ \\midrule Original rule, growing memory")
    assert [out[0][4], A["improved_growing"][4]] == [int(x.replace(",", "")) for x in w], w
    for row, a, pct in (("Original rule, growing memory", "original_growing", True),
                        ("Improved rule, growing memory", "improved_growing", True),
                        ("Improved rule, frozen memory", "improved_frozen", True), ("No memory (level 8)", "default", True),
                        ("Mean cost regret, original rule", "original_growing", False),
                        ("Mean cost regret, improved rule (growing)", "improved_growing", False)):
        w = _paper(re.escape(row) + r" &.*? & ([\d.]+)(?:\\%)? \\\\")
        assert _as_written(100 * A[a][5] / A[a][4] if pct else E[a]["all"]["mean_regret"], w[0]), (row, w)
    w = _paper(r"and in ([\d.]+)\\% of ([\d,]+) decisions on ([\d,]+) further verified classes")      # abstract
    assert _as_written(100 * A["improved_growing"][5] / A["improved_growing"][4], w[0]) and \
        [A["improved_growing"][4], out[0][4]] == [int(x.replace(",", "")) for x in w[1:]], w
    _write("nb_memory.csv", ["qoi", "target", "agent", "agent_label", "decisions", "misses", "miss_pct", "feasible",
                             "mean_extra_cost"], out)


def main():
    predictions_by_study()
    nb()
    nb_memory()


if __name__ == "__main__":
    main()
