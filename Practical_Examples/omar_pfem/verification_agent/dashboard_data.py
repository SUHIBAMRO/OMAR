"""Data files of the agent dashboard (30 Dec 2026), made only from stored, checked results:

  predictions_by_study.csv   the paper's Appendix A table (every row checked by paper/platform_paper/audit_numbers.py)
  nb_learning.csv            round NB: median test errors and costs per model and training-set size (nb_score.json)
  nb_breakeven.csv           round NB: per-class break-even of Transolver-FiLM at n = 100 and 1,000 (nb_score.json)
  nb_predictions.csv         round NB: the 11 pre-registered predictions, prediction and verdict (nb_score.json)
  nb_memory.csv              round NB: the memory's choice of mesh level on 4,082 new classes, miss rate and extra cost per
                             quantity, target and agent (knowledge_experiment_nb.json)

    python -m omar_pfem.verification_agent.dashboard_data      -> writes verification_agent/dashboard/*.csv and checks
                                                                  them against the numbers in the paper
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
    assert sums == [243, 165, 74, 4], sums                      # the totals of paper, report and email (30 Dec)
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
    # the numbers written in the paper, report and email (30 Dec), rounded as written there
    assert [round(D[("DeepONet", n)][3], 2 if n < 500 else 3) for n in (100, 250, 500, 1000)] == [0.22, 0.12, 0.070, 0.038]
    assert round(D[("DeepONet", 100)][4], 1) == 3.1 and round(D[("DeepONet", 1000)][4], 2) == 0.62
    assert round(D[("Transolver-FiLM", 1000)][3], 3) == 0.037 and round(D[("Transolver-FiLM", 1000)][4], 2) == 0.18
    assert D[("DeepONet", 100)][2] == 400 and D[("Transolver-FiLM", 1000)][2] == 200
    assert round(D[("Transolver-FiLM", 1000)][5], 1) == 2.8 and round(D[("Transolver-FiLM", 1000)][6], 1) == 5.6
    assert round(D[("Transolver-FiLM", 1000)][7], 1) == 3.1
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
    assert round(st.median(b[1] for b in B)) == 94764 and round(st.median(b[2] for b in B)) == 909293
    assert sum(b[3] == "yes" for b in B) == 23 and sum(b[4] == "yes" for b in B) == 163
    assert all(b[2] > b[1] for b in B)                           # grew in all 200 classes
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
    _write("nb_memory.csv", ["qoi", "target", "agent", "agent_label", "decisions", "misses", "miss_pct", "feasible",
                             "mean_extra_cost"], out)


def main():
    predictions_by_study()
    nb()
    nb_memory()


if __name__ == "__main__":
    main()
