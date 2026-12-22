"""Figures of the platform paper from the stored results (run from the repository root):
    python paper/platform_paper/make_figures.py
1. gallery.pdf   - 24 generated class geometries (largest parameter values) from generated_classes.json
2. memory.pdf    - miss rate of the agents along the sequence of the 1,000-class run (knowledge_experiment_k.json)
3. breakeven.pdf - Transolver-FiLM vs DeepONet on the 24 classes of round NG: H1 error and break-even (ng_score.json)
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VA = os.path.join(ROOT, "Practical_Examples", "omar_pfem", "verification_agent")
OUT = os.path.join(ROOT, "paper", "platform_paper", "figures")
sys.path.insert(0, os.path.join(ROOT, "Practical_Examples"))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#1f4e79", "#c55a11", "#7f7f7f"


def gallery():
    from omar_pfem.verification_agent import class_generator as CG
    specs = json.load(open(os.path.join(VA, "generated_classes.json")))
    pick = [s for s in specs if "material" not in s][1156:1156 + 24]          # the first 24 classes of round NB
    fig, axs = plt.subplots(4, 6, figsize=(7.0, 3.4))
    for ax, s in zip(axs.ravel(), pick):
        d = CG.describe(s)([1.3, 1.4, 0.3, 0.0])
        o = np.array(d["domain"]["outer"] + [d["domain"]["outer"][0]])
        ax.fill(o[:, 0], o[:, 1], color="#dce6f2", lw=0.6, ec=C1)
        for h in d["domain"].get("holes", []):
            if "circle" in h:
                cx, cy, r = h["circle"]
                ax.add_patch(plt.Circle((cx, cy), r, color="white", ec=C1, lw=0.6))
        ax.plot([0, 0], [0, s["H"]], color="k", lw=1.6)                           # clamped edge
        ax.annotate("", xy=(s["W"] * 1.12, s["H"] / 2) if s["load"] == "tension" else (s["W"], -0.35 * s["H"]),
                    xytext=(s["W"], s["H"] / 2), arrowprops=dict(arrowstyle="->", color=C2, lw=0.8))
        ax.set_aspect("equal")
        ax.set_xlim(-1, 27)
        ax.set_ylim(-4, 11)
        ax.axis("off")
        ax.set_title(s["name"].split("_")[0], fontsize=6, pad=1)
    fig.tight_layout(pad=0.2)
    fig.savefig(os.path.join(OUT, "gallery.pdf"))


def memory():
    E = json.load(open(os.path.join(VA, "knowledge_experiment_k.json")))
    rows = E["rows"]
    pos = np.array(sorted({r["position"] for r in rows}))
    bins = np.array_split(pos, 10)
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for name, lab, col, ls in (("original_growing", "original rule", C3, "--"), ("improved_frozen", "improved, frozen memory", C2, ":"),
                               ("improved_growing", "improved, growing memory", C1, "-")):
        y = [100 * np.mean([r[name + "_miss"] for r in rows if r["position"] in set(b)]) for b in bins]
        x = [np.mean(b) for b in bins]
        ax.plot(x, y, ls, color=col, marker="o", ms=2.5, lw=1, label=lab)
    ax.set_yscale("log")
    ax.set_yticks([2, 5, 10, 20, 50, 100])
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("position of the class in the drawn sequence")
    ax.set_ylabel("missed decisions (%)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "memory.pdf"))


def breakeven():
    S = json.load(open(os.path.join(VA, "ng_score.json")))["per_class"]
    cls = sorted(S, key=lambda c: S[c]["operators"]["transolver_film"]["qoi"]["rel_H1"]["op_error"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.2))
    x = np.arange(len(cls))
    for arch, col, lab in (("deeponet", C2, "DeepONet"), ("transolver_film", C1, "Transolver-FiLM")):
        h1 = [100 * S[c]["operators"][arch]["qoi"]["rel_H1"]["op_error"] for c in cls]
        be = [S[c]["operators"][arch]["qoi"]["rel_L2"]["break_even_batch1"] for c in cls]
        a1.plot(x, h1, "o", ms=3, color=col, label=lab)
        a2.plot(x, be, "o", ms=3, color=col, label=lab)
    a1.set_ylabel("test $H^1$ error (%)")
    a2.set_ylabel("break-even (queries)")
    a2.set_yscale("log")
    for a in (a1, a2):
        a.set_xticks([])
        a.set_xlabel("class (sorted by Transolver-FiLM $H^1$ error)")
    a1.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "breakeven.pdf"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in (gallery, memory, breakeven):
        f()
        print("wrote", f.__name__)
