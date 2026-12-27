"""Figures of the third set of agent rounds (27 Dec 2026), made from the stored results only.

    python -m omar_pfem.verification_agent.round_figures al2      -> figures/al2/*.png|pdf
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
SHORT = {"B_nh_cook": "B (Cook)", "D_nh_two_holes": "D (two holes)", "E_nh_square_hole": "E (square hole)",
         "F_nh_notched_bar": "F (notched bar)", "G_nh_stepped_plate": "G (stepped plate)",
         "H_nh_beam_hole": "H (beam with hole)"}
COL = {"random90": "#6b6b6b", "certificate": "#c0392b", "certsub": "#e67e22"}
LAB = {"random90": "random", "certificate": "certificate, whole pool", "certsub": "certificate, 20 candidates"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def _save(fig, sub, name):
    d = os.path.join(FIG, sub)
    os.makedirs(d, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(d, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    print("wrote", os.path.join(d, name + ".png|pdf"))


def al2(score_file=None):
    plt = _plt()
    S = json.load(open(score_file or os.path.join(HERE, "al2_score.json")))
    P = S["per_class"]
    C = list(P)
    x = [10 + 10 * k for k in range(9)]
    # 1. learning curves with the equal-cost label counts
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.2), sharex=True)
    for ax, c in zip(axs.flat, C):
        d = P[c]
        ax.plot(x, d["random_curve"], "o-", color=COL["random90"], ms=3.5, lw=1.4, label=LAB["random90"])
        for s, key in (("certificate", "certificate_curve"), ("certsub", "certsub_curve")):
            ax.plot(x[:5], d[key], "s-" if s == "certificate" else "^-", color=COL[s], ms=3.5, lw=1.4, label=LAB[s])
            ne = min(d[s]["n_eq"], 90)
            ax.axvline(ne, color=COL[s], ls=":", lw=1.1)
            ax.plot([ne], [d[s]["random_at_n_eq"]], "o", mfc="white", mec=COL[s], ms=6, zorder=5)
            if d[s]["n_eq_capped"]:
                ax.annotate(f"equal cost {d[s]['n_eq']:.0f} > 90", (ne, d[s]["random_at_n_eq"]), xytext=(-4, 10),
                            textcoords="offset points", ha="right", fontsize=7, color=COL[s])
        ax.set_yscale("log")
        ax.set_title(SHORT.get(c, c))
        ax.grid(alpha=0.25, which="both")
    for ax in axs[1]:
        ax.set_xlabel("labels (reference solves)")
    for ax in axs[:, 0]:
        ax.set_ylabel("mean test rel. L2 error")
    h, l = axs[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color="k", ls=":", lw=1.1))
    l.append("equal total cost (dotted line; circle: random error there)")
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _save(fig, "al2", "learning_curves_equal_cost")
    plt.close(fig)

    # 2. break-even: label time / candidate time needed for the selection to pay, against the actual ratio
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.38
    top = 1.0
    for j, s in enumerate(("certificate", "certsub")):
        for i, c in enumerate(C):
            d = P[c][s]
            xi = i + (j - 0.5) * w
            act = d["actual_label_over_candidate_time"]
            be = d["breakeven_label_over_candidate_time"]
            ax.bar(xi, act, w * 0.9, color=COL[s], alpha=0.85, label=f"{LAB[s]}: actual" if i == 0 else None)
            top = max(top, act)
            if isinstance(be, (int, float)):
                ax.plot([xi - w * 0.45, xi + w * 0.45], [be, be], color="k", lw=2,
                        label="needed to pay at equal cost" if (i == 0 and j == 0) else None)
                top = max(top, be)
            elif str(be).startswith("<"):
                v = float(str(be)[1:])
                ax.annotate("", (xi, v * 0.6), (xi, v), arrowprops=dict(arrowstyle="->", lw=1.5))
                ax.plot([xi - w * 0.45, xi + w * 0.45], [v, v], color="k", lw=2)
            else:   # "never": random is already as good at 50 labels
                ax.text(xi, act * 1.15, "never", ha="center", fontsize=7, rotation=90, va="bottom")
    ax.set_yscale("log")
    ax.set_ylim(top=top * 4)
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels([SHORT.get(c, c) for c in C], fontsize=8)
    ax.set_ylabel("time of one label / time of one candidate score")
    ax.set_title("Selection pays at equal cost where the bar is above the black mark", fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=3, loc="upper left")
    ax.grid(alpha=0.25, axis="y", which="both")
    fig.tight_layout()
    _save(fig, "al2", "breakeven_ratio")
    plt.close(fig)

    # 3. cost of a run with 50 labels: labels, candidate scoring, intermediate trainings (seconds, this machine)
    fig, ax = plt.subplots(figsize=(9, 4))
    for j, s in enumerate(("certificate", "certsub")):
        for i, c in enumerate(C):
            d = P[c]
            xi = i + (j - 0.5) * w
            lab = 50 * d["label_seconds"]
            sel = d[s]["selection_seconds"]
            trn = d[s]["intermediate_training_seconds"]
            trn = 0.0 if trn is None or not np.isfinite(trn) else trn
            ax.bar(xi, lab, w * 0.9, color="#4a6fa5", label="50 labels" if i == 0 and j == 0 else None)
            ax.bar(xi, sel, w * 0.9, bottom=lab, color=COL[s], label=f"scoring: {LAB[s]}" if i == 0 else None)
            ax.bar(xi, trn, w * 0.9, bottom=lab + sel, color="#bbbbbb", hatch="//" if j else None,
                   label="4 intermediate trainings (measured in the runs)" if i == 0 and j == 0 else None)
    ax.set_xticks(range(len(C)))
    ax.set_xticklabels([SHORT.get(c, c) for c in C], fontsize=8)
    ax.set_ylabel("seconds (labels and scoring: one process, calibrated)")
    ax.set_title("Cost of one active-learning run to 50 labels (left bar: whole pool; right bar: 20 candidates)",
                 fontsize=9)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    _save(fig, "al2", "cost_per_run")
    plt.close(fig)


def main(what):
    if what == "al2":
        al2()
