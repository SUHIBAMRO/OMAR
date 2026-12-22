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


# ----------------------------------------------------------------------------------- result figures (22 Dec)
HAND = [("A", "class_A"), ("B", "B_nh_cook"), ("C", "C_nh_l_bracket"), ("D", "D_nh_two_holes"), ("E", "E_nh_square_hole"),
        ("F", "F_nh_notched_bar"), ("G", "G_nh_stepped_plate"), ("H", "H_nh_beam_hole")]
NAMES = {"A": "plate with hole", "B": "Cook panel", "C": "L-bracket", "D": "two holes", "E": "square hole",
         "F": "notched bar", "G": "stepped plate", "H": "cantilever with hole"}


def _sample(cls, i=0):
    z = np.load(os.path.join(VA, "no_runs", cls, "test.npz"))
    return z[f"nodes_{i}"], z[f"elements_{i}"], z[f"u_{i}"]


def solutions():
    """Reference solutions of the hand-made classes B-H (test sample 0): displacement magnitude on the deformed
    reference mesh (vertex triangulation of the P2 mesh), deformation shown at true scale."""
    import matplotlib.tri as mtri
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.3))
    for ax, (k, cls) in zip(axs.ravel(), HAND):
        if not os.path.exists(os.path.join(VA, "no_runs", cls, "test.npz")):
            ax.axis("off")
            continue
        x, e, u = _sample(cls)
        xd = x + u
        tri = mtri.Triangulation(xd[:, 0], xd[:, 1], e[:, :3])
        m = np.linalg.norm(u, axis=1)
        tc = ax.tripcolor(tri, m, shading="gouraud", cmap="viridis")
        ax.triplot(tri, lw=0.08, color="w", alpha=0.6)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{k} {NAMES[k]}", fontsize=7, pad=2)
        cb = fig.colorbar(tc, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=5)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "solutions.pdf"), dpi=300)


def grading():
    """Graded reference mesh of the L-bracket (C) near its re-entrant corner, three zoom levels."""
    import matplotlib.tri as mtri
    x, e, _ = _sample("C_nh_l_bracket")
    v = x[e[:, :3]]
    area = 0.5 * np.abs((v[:, 1, 0] - v[:, 0, 0]) * (v[:, 2, 1] - v[:, 0, 1]) - (v[:, 2, 0] - v[:, 0, 0]) * (v[:, 1, 1] - v[:, 0, 1]))
    c = v[np.argmin(area)].mean(0)                                   # the corner: smallest element
    span = np.ptp(x, axis=0).max()
    tri = mtri.Triangulation(x[:, 0], x[:, 1], e[:, :3])
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    lo, hi = x.min(0), x.max(0)
    wins = [((lo + hi) / 2, span * 1.05), (c, span / 20), (c, span / 400)]
    for i, (ax, (cc, w)) in enumerate(zip(axs, wins)):
        ax.triplot(tri, lw=0.25 if i else 0.1, color=C1)
        ax.set_xlim(cc[0] - w / 2, cc[0] + w / 2)
        ax.set_ylim(cc[1] - w / 2, cc[1] + w / 2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("whole mesh" if i == 0 else f"zoom, window {w:.2g}", fontsize=7)
        if i < 2:
            nw = wins[i + 1][1]
            ax.add_patch(plt.Rectangle((c[0] - nw / 2, c[1] - nw / 2), nw, nw, fill=False, ec=C2, lw=0.8))
    fig.suptitle(f"L-bracket reference mesh: {len(e)} P2 elements, smallest element {np.sqrt(area.min()):.1e}", fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grading.pdf"))


def hp():
    """Energy error against unknowns at the re-entrant corner of the L-shape (exact Williams solution)."""
    R = json.load(open(os.path.join(VA, "reentrant_result.json")))
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    sty = {"U1": ("uniform h, P1", C3, "o-"), "U2": ("uniform h, P2", C3, "s--"), "G1_2": ("graded h, P1", C2, "o-"),
           "G2_4": ("graded h, P2", C2, "s--"), "P": ("p on a fixed mesh", "#548235", "^-"), "HP": ("hp, geometric mesh", C1, "D-")}
    for k, (lab, col, st) in sty.items():
        rows = R.get(k)
        if not isinstance(rows, list):
            continue
        n = [r["n_dof"] for r in rows if r.get("energy_error_rel")]
        er = [r["energy_error_rel"] for r in rows if r.get("energy_error_rel")]
        ax.loglog(n, er, st, color=col, ms=3, lw=0.9, label=lab)
    ax.set_xlabel("unknowns")
    ax.set_ylabel("relative energy error")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "hp.pdf"))


def fem_vs_no():
    """Mean error of finite-element levels 2-8 against the reference (lines) and of Transolver-FiLM with the H1
    loss (dashed level), displacement L2 and stress L2, for the eight hand-made classes."""
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    for j, (k, cls) in enumerate(HAND):
        qf = os.path.join(VA, "no_runs", cls, "qoi_fem_coarse.json")
        of = os.path.join(VA, "no_zoo_runs", "final", cls, "transolver_film_l2h1_seed0.json")
        if not (os.path.exists(qf) and os.path.exists(of)):
            continue
        rows = json.load(open(qf))["rows"]
        S = json.load(open(of))["qoi_summary"]
        for ax, q in zip(axs, ("rel_L2", "stress_L2")):
            lv = sorted({r["n"] for r in rows})
            m = [np.nanmean([r[q] for r in rows if r["n"] == n and r.get(q) is not None]) for n in lv]
            ax.semilogy(lv, m, "o-", color=cols[j], ms=2.5, lw=0.9, label=k)
            if S.get(q) and S[q].get("mean") is not None and np.isfinite(S[q]["mean"]):
                ax.axhline(S[q]["mean"], color=cols[j], ls=":", lw=0.8)
    axs[0].set_ylabel("mean relative error")
    axs[0].set_title("displacement $L^2$", fontsize=8)
    axs[1].set_title("stress $L^2$", fontsize=8)
    for a in axs:
        a.set_xlabel("finite-element level")
    axs[1].legend(frameon=False, fontsize=6, ncol=2, title="FEM (solid), operator (dotted)", title_fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fem_vs_no.pdf"))


def mms():
    """Manufactured solutions (rerun): FEM error against the exact field over the levels for the 2D smooth
    families, with the operators' errors at the right."""
    S = json.load(open(os.path.join(VA, "ms_score.json")))["per_class"]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for c, v in S.items():
        if not v or not c.endswith("smooth"):
            continue
        lv = sorted(int(n) for n in v["fem"])
        ax.loglog(lv, [v["fem"][str(n)]["rel_L2"] for n in lv], "-", color=C3, lw=0.6, alpha=0.8)
        ax.loglog([16], [v["reference"]["rel_L2"]], "o", color=C1, ms=2.5)
        ax.loglog([24], [v["ops"]["transolver_film"]["rel_L2"]], "s", color=C2, ms=2.5)
        ax.loglog([32], [v["ops"]["deeponet"]["rel_L2"]], "^", color="#548235", ms=2.5)
    ax.plot([], [], "-", color=C3, label="FEM levels 2-8")
    ax.plot([], [], "o", color=C1, label="reference FEM")
    ax.plot([], [], "s", color=C2, label="Transolver-FiLM")
    ax.plot([], [], "^", color="#548235", label="DeepONet")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([2, 4, 8, 16, 24, 32])
    ax.set_xticklabels(["2", "4", "8", "ref", "FiLM", "DON"], fontsize=6)
    ax.set_ylabel("relative $L^2$ error vs exact")
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "mms.pdf"))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "results":
    for f in (solutions, grading, hp, fem_vs_no, mms):
        try:
            f()
            print("wrote", f.__name__)
        except Exception as ex:                                  # noqa: BLE001
            print("FAILED", f.__name__, type(ex).__name__, ex)
