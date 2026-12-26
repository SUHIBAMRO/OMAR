"""Figures of the platform paper from the stored results (run from the repository root):
    python paper/platform_paper/make_figures.py
1. gallery.pdf   - 24 generated class geometries (largest parameter values) from generated_classes.json
2. memory.pdf    - miss rate of the agents along the sequence of the 1,000-class run (knowledge_experiment_k.json)
3. breakeven.pdf - Transolver-FiLM vs DeepONet on the 24 classes of round NG: H1 error and break-even (ng_score.json)
Further groups (all from stored run results, nothing re-solved or retrained):
    results  - solutions, grading, hp, fem_vs_no, mms
    more     - learning, meshdep, errdist
    samples  - samples_A..H (four stored test samples per hand-made class), samples_generated
    gpu      - gpu_solver (claim.json), gpu_reference (reference.json), gpu_batch (ng_runs/*/bench.json)
    preds D  - pred_A..H and bodies3d from the files packed by "go.sh figs" and unpacked into directory D
The functions load_ramp (re-solve) and case_no (local retrain) are kept for reference but not used in the paper.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import matplotlib.figure
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VA = os.path.join(ROOT, "Practical_Examples", "omar_pfem", "verification_agent")
OUT = os.path.join(ROOT, "paper", "platform_paper", "figures")
sys.path.insert(0, os.path.join(ROOT, "Practical_Examples"))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3 = "#1f4e79", "#c55a11", "#7f7f7f"
_cb0 = matplotlib.figure.Figure.colorbar


def _colorbar(self, *a, **k):
    """Colour bars without the crowded minor tick labels of logarithmic scales."""
    cb = _cb0(self, *a, **k)
    from matplotlib.colors import LogNorm
    ax_ = cb.ax.xaxis if cb.orientation == "horizontal" else cb.ax.yaxis
    if isinstance(cb.norm, LogNorm):
        sub = (1.0,) if cb.norm.vmax / cb.norm.vmin > 300 else (1.0, 2.0, 5.0)
        cb.locator = matplotlib.ticker.LogLocator(base=10, subs=sub)
        cb.formatter = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if 1e-3 <= v < 1e4 else f"{v:.0e}")
        cb.update_ticks()
    ax_.set_minor_formatter(matplotlib.ticker.NullFormatter())
    return cb


matplotlib.figure.Figure.colorbar = _colorbar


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
    """One panel per hand-made class: mean error of finite-element levels 2-8 against the verified reference (solid,
    qoi_fem_coarse.json) and of Transolver-FiLM trained with the H1 loss (dashed, final run seed 0), for the
    displacement and the stress."""
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.6), sharex=True)
    for ax, (k, cls) in zip(axs.ravel(), HAND):
        qf = os.path.join(VA, "no_runs", cls, "qoi_fem_coarse.json")
        qx = os.path.join(VA, "no_runs", cls, "qoi_fem_coarse_exact.json")   # 26 Dec, round QA: exact P2 gradients
        qf = qx if os.path.exists(qx) else qf
        of = os.path.join(VA, "no_zoo_runs", "final", cls, "transolver_film_l2h1_seed0.json")
        ax.set_title(f"{k} {NAMES[k]}", fontsize=7, pad=2)
        if not (os.path.exists(qf) and os.path.exists(of)):
            ax.text(0.5, 0.5, "no data", transform=ax.transAxes, ha="center")
            continue
        rows = json.load(open(qf))["rows"]
        S = json.load(open(of))["qoi_summary"]
        for q, col in (("rel_L2", C1), ("stress_L2", C2)):
            lv = sorted({r["n"] for r in rows})
            m = [np.nanmean([r[q] for r in rows if r["n"] == n and r.get(q) is not None]) for n in lv]
            ax.semilogy(lv, m, "o-", color=col, ms=2.5, lw=1)
            if S.get(q) and S[q].get("mean") is not None and np.isfinite(S[q]["mean"]):
                ax.axhline(S[q]["mean"], color=col, ls="--", lw=1)
        ax.set_xticks([2, 4, 6, 8])
        ax.tick_params(labelsize=6)
    for ax in axs[1]:
        ax.set_xlabel("finite-element level", fontsize=7)
    for ax in axs[:, 0]:
        ax.set_ylabel("mean relative error", fontsize=7)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=C1, marker="o", ms=2.5, label="FEM, displacement"),
         Line2D([], [], color=C1, ls="--", label="operator, displacement"),
         Line2D([], [], color=C2, marker="o", ms=2.5, label="FEM, stress"),
         Line2D([], [], color=C2, ls="--", label="operator, stress")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(OUT, "fem_vs_no.pdf"))
    plt.close(fig)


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


ARCH_LABEL = {"deeponet": "DeepONet", "deeponet_ff": "DeepONet-FF", "transolver": "Transolver",
              "transolver_film": "Transolver-FiLM", "lno": "LNO", "gnot": "GNOT", "mgn": "MeshGraphNet",
              "transolver_pp": "Transolver++", "transolver3": "Transolver-3", "geotransolver": "GeoTransolver",
              "mgn_t": "MGN-Transformer", "smart": "SMART"}


def learning():
    """Learning curves on class A (50-400 training samples, seed 0)."""
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    archs = sorted({f.split("_n")[0] for f in os.listdir(os.path.join(VA, "no_zoo_runs", "curve"))})
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    for j, a in enumerate(archs):
        pts = []
        for n in (50, 100, 200, 400):
            f = os.path.join(VA, "no_zoo_runs", "curve", f"{a}_n{n}_seed0.json")
            if os.path.exists(f):
                r = json.load(open(f))
                if r.get("mean_rel_L2") is not None:
                    pts.append((n, r["mean_rel_L2"]))
        if len(pts) > 1:
            n, e = zip(*pts)
            ax.loglog(n, e, "o-", ms=2.5, lw=0.9, color=cols[j % 10], label=ARCH_LABEL.get(a, a))
    ax.set_xlabel("training samples")
    ax.set_ylabel("mean relative $L^2$ error")
    ax.set_xticks([50, 100, 200, 400])
    ax.set_xticklabels(["50", "100", "200", "400"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(frameon=False, fontsize=5.5, ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "learning.pdf"))


def meshdep():
    """Zero-shot inference on independent meshes at half and twice the reference resolution (no_zoo_resolution.json):
    median over the eight hand-made classes of (test error on the new mesh) / (test error on the training mesh)."""
    d = json.load(open(os.path.join(VA, "no_zoo_resolution.json")))["inference"]
    archs = [a for a in ARCH_LABEL if a in d and d[a].get("coarser")]
    med = {a: {sd: 1 + np.median([v for v in d[a][sd].values() if v is not None]) for sd in ("coarser", "finer")}
           for a in archs}
    archs.sort(key=lambda a: med[a]["coarser"])
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    y = np.arange(len(archs))
    ax.axvspan(0.9, 1.1, color="#e2f0d9", lw=0)
    ax.axvline(1, color="k", lw=0.5)
    for j, a in enumerate(archs):
        ax.plot([med[a]["finer"], med[a]["coarser"]], [j, j], color="0.8", lw=1, zorder=1)
    ax.plot([med[a]["coarser"] for a in archs], y, "o", color=C2, ms=4, label="half the resolution")
    ax.plot([med[a]["finer"] for a in archs], y, "s", color=C1, ms=4, label="twice the resolution")
    ax.set_yticks(y)
    ax.set_yticklabels([ARCH_LABEL[a] for a in archs], fontsize=6.5)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 3, 5])
    ax.set_xticklabels(["x1", "x2", "x3", "x5"])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("error ratio: new mesh / training mesh")
    ax.text(1.0, len(archs) - 0.4, "within 10%", fontsize=5.5, ha="center", color="#548235")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "meshdep.pdf"))
    plt.close(fig)


def errdist():
    """Per-sample test errors (25 samples, seed 0) of four operators on the eight hand-made classes."""
    runs = [("deeponet_l2", "DeepONet, $L^2$", C3), ("deeponet_l2h1", "DeepONet, $H^1$", "#a6a6a6"),
            ("transolver_film_l2", "Transolver-FiLM, $L^2$", "#9dc3e6"), ("transolver_film_l2h1", "Transolver-FiLM, $H^1$", C1)]
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    for j, (k, cls) in enumerate(HAND):
        for i, (tag, lab, col) in enumerate(runs):
            f = os.path.join(VA, "no_zoo_runs", "final", cls, f"{tag}_seed0.json")
            if not os.path.exists(f):
                continue
            e = [r["rel_L2"] for r in json.load(open(f))["rows"]]
            b = ax.boxplot([e], positions=[j * 5 + i], widths=0.7, patch_artist=True, showfliers=True,
                           flierprops=dict(ms=1.5), medianprops=dict(color="k", lw=0.8))
            b["boxes"][0].set_facecolor(col)
    ax.set_yscale("log")
    ax.set_xticks([j * 5 + 1.5 for j in range(len(HAND))])
    ax.set_xticklabels([f"{k}" for k, _ in HAND])
    ax.set_ylabel("relative $L^2$ error per test sample")
    for tag, lab, col in runs:
        ax.plot([], [], "s", color=col, label=lab)
    ax.legend(frameon=False, fontsize=6, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "errdist.pdf"))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "more":
    for f in (learning, meshdep, errdist):
        try:
            f()
            print("wrote", f.__name__)
        except Exception as ex:                                  # noqa: BLE001
            print("FAILED", f.__name__, type(ex).__name__, ex)


def bodies3d(src=None):
    """The six 3D bodies at the centre of their parameter box: displacement magnitude on the deformed boundary
    surface (true scale). The solutions are recomputed with no_zoo3d.solve and saved to src (npz per body)."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    src = src or os.environ.get("SOL3D", "")
    order = [("T1_plate_hole_tension", "T1 plate with hole"), ("C2_cube_spherical_cavity", "C2 cube with cavity"),
             ("C3_twisted_cuboid", "C3 twisted cuboid"), ("C4_hollow_sphere_pressure", "C4 hollow sphere"),
             ("C5_grooved_shaft", "C5 grooved shaft"), ("C6_L_bracket_bolt", "C6 L-bracket")]
    fig = plt.figure(figsize=(7.0, 4.2))
    for k, (cls, title) in enumerate(order):
        f = os.path.join(src, cls + ".npz")
        ax = fig.add_subplot(2, 3, k + 1, projection="3d")
        ax.set_axis_off()
        ax.set_title(title, fontsize=7, pad=0)
        if not os.path.exists(f):
            continue
        z = np.load(f)
        x, e, u = z["x"], z["e"][:, :4], z["u"]
        faces = np.concatenate([e[:, [0, 1, 2]], e[:, [0, 1, 3]], e[:, [0, 2, 3]], e[:, [1, 2, 3]]])
        key = np.sort(faces, 1)
        _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        bnd = faces[cnt[inv.ravel()] == 1]                                  # faces that belong to one tetrahedron
        xd = x + u
        m = np.linalg.norm(u, axis=1)[bnd].mean(1)
        cm = plt.cm.viridis(m / (m.max() + 1e-30))                           # zero to the largest displacement
        pc = Poly3DCollection(xd[bnd], facecolors=cm, edgecolors=(1, 1, 1, 0.15), linewidths=0.05)
        ax.add_collection3d(pc)
        lo, hi = xd.min(0), xd.max(0)
        c, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.view_init(elev=22, azim=-58)
        ax.set_title(f"{title}\nmax $|u|$ = {np.linalg.norm(u, axis=1).max():.3g}", fontsize=7, pad=0)
    fig.tight_layout(pad=0.1)
    fig.savefig(os.path.join(OUT, "bodies3d.pdf"), dpi=250)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "3d":
    bodies3d(sys.argv[2] if len(sys.argv) > 2 else None)
    print("wrote bodies3d")


# ----------------------------------------------------------------------------------- case-study fields (22 Dec)
def von_mises(x, e, u, mu, lam):
    """Cauchy von Mises stress per element at the centroid of each P2 triangle (plane strain, neo-Hookean),
    from the isoparametric P2 gradients (node order: vertices, then edges 01, 12, 02)."""
    s = t = 1.0 / 3.0
    l = 1 - s - t
    dS = np.array([-(4 * l - 1), 4 * s - 1, 0.0, 4 * (l - s), 4 * t, -4 * t])
    dT = np.array([-(4 * l - 1), 0.0, 4 * t - 1, -4 * s, 4 * s, 4 * (l - t)])
    Xe, Ue = x[e], u[e]                                                  # (ne, 6, 2)
    Jm = np.stack([Xe.T @ dS if False else np.einsum("eac,a->ec", Xe, dS), np.einsum("eac,a->ec", Xe, dT)], -1)
    Ji = np.linalg.inv(Jm)                                                # (ne, 2, 2): d(s,t)/dx
    Gu = np.stack([np.einsum("eac,a->ec", Ue, dS), np.einsum("eac,a->ec", Ue, dT)], -1) @ Ji
    F = np.eye(2) + Gu
    J = np.linalg.det(F)
    B = F @ np.transpose(F, (0, 2, 1))
    sig = (mu * (B - np.eye(2)) + (lam * np.log(np.abs(J)))[:, None, None] * np.eye(2)) / J[:, None, None]
    szz = lam * np.log(np.abs(J)) / J
    sxx, syy, sxy = sig[:, 0, 0], sig[:, 1, 1], sig[:, 0, 1]
    return np.sqrt(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3 * sxy ** 2)


def _material(cls, p):
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import geometry2d as G2
    key = {"class_A": "A_nh_plate_hole"}.get(cls, cls)
    pr = G2.make(P.CLASSES[key]["description"](list(p)))
    return float(pr.mu), float(pr.lame)


def _field_panel(ax, x, e, val, title, norm=None, cmap="magma", deform=None):
    import matplotlib.tri as mtri
    xd = x + (deform if deform is not None else 0)
    tri = mtri.Triangulation(xd[:, 0], xd[:, 1], e[:, :3])
    tc = ax.tripcolor(tri, facecolors=val, cmap=cmap, norm=norm, edgecolors="face", lw=0.05, rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=6, pad=2)
    return tc


def stress_hand():
    """Von Mises stress of the reference solutions of the eight hand-made classes (first test sample), log scale."""
    from matplotlib.colors import LogNorm
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 3.3))
    for ax, (k, cls) in zip(axs.ravel(), HAND):
        z = np.load(os.path.join(VA, "no_runs", cls, "test.npz"))
        x, e, u = z["nodes_0"], z["elements_0"], z["u_0"]
        mu, lam = _material(cls, z["params"][0])
        vm = von_mises(x, e, u, mu, lam)
        lo = max(np.percentile(vm, 1), 1e-6)
        tc = _field_panel(ax, x, e, vm, f"{k} {NAMES[k]}", norm=LogNorm(lo, vm.max()), deform=u)
        cb = fig.colorbar(tc, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=5)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "stress_hand.pdf"), dpi=300)


def stress_generated():
    """Von Mises stress of reference solutions of generated classes (first test sample)."""
    from matplotlib.colors import LogNorm
    cls = [c for c in sorted(os.listdir(os.path.join(VA, "no_runs"))) if c.startswith("X") and
           os.path.exists(os.path.join(VA, "no_runs", c, "test.npz"))][:8]
    fig, axs = plt.subplots(2, 4, figsize=(7.0, 2.6))
    for ax, c in zip(axs.ravel(), cls):
        z = np.load(os.path.join(VA, "no_runs", c, "test.npz"))
        x, e, u = z["nodes_0"], z["elements_0"], z["u_0"]
        mu, lam = _material(c, z["params"][0])
        vm = von_mises(x, e, u, mu, lam)
        tc = _field_panel(ax, x, e, vm, c.split("_")[0], norm=LogNorm(max(np.percentile(vm, 1), 1e-6), vm.max()), deform=u)
        cb = fig.colorbar(tc, ax=ax, fraction=0.04, pad=0.02)
        cb.ax.tick_params(labelsize=5)
    for ax in axs.ravel()[len(cls):]:
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "stress_generated.pdf"), dpi=300)


def load_ramp(cls="H_nh_beam_hole"):
    """Deformation under increasing load (25, 50, 75, 100% of the largest load of the class box), other parameters at
    the box centre, reference mesh: von Mises stress on the deformed configuration (true scale, one colour scale)."""
    from omar_pfem.verification_agent import dataset_platform as P
    from omar_pfem.verification_agent import no_data as ND
    from matplotlib.colors import LogNorm
    C = P.CLASSES[cls]
    ref = json.load(open(os.path.join(VA, "no_runs", cls, "pilot.json")))["reference"]
    lk = [k for k in C["names"] if k in ("tx", "ty", "F", "load")][0]
    p0 = {k: float(np.mean(C["box"][k])) for k in C["names"]}
    hi = C["box"][lk][0] if abs(C["box"][lk][0]) > abs(C["box"][lk][1]) else C["box"][lk][1]
    res = []
    for f in (0.25, 0.5, 0.75, 1.0):
        p = dict(p0, **{lk: hi * f})
        s = P.solve(cls, [p[k] for k in C["names"]], ref["level"], ref["mesh"])
        x, e, u = ND.nodal(s)
        mu, lam = _material(cls, [p[k] for k in C["names"]])
        res.append((f, x, e, u, von_mises(x, e, u, mu, lam)))
    vmax = max(r[4].max() for r in res)
    vmin = max(min(np.percentile(r[4], 1) for r in res), 1e-6)
    fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.8))
    for ax, (f, x, e, u, vm) in zip(axs, res):
        tc = _field_panel(ax, x, e, vm, f"{int(100 * f)}% load, max $|u|$ = {np.linalg.norm(u, axis=1).max():.2f}",
                          norm=LogNorm(vmin, vmax), deform=u)
    lo, hi_ = np.min([r[1] + r[3] for r in res], axis=(0, 1)), np.max([r[1] + r[3] for r in res], axis=(0, 1))
    for ax in axs:
        ax.set_xlim(lo[0] - 0.3, hi_[0] + 0.3)
        ax.set_ylim(lo[1] - 0.3, hi_[1] + 0.3)
    cb = fig.colorbar(tc, ax=axs, fraction=0.015, pad=0.01)
    cb.ax.tick_params(labelsize=5)
    fig.savefig(os.path.join(OUT, f"load_ramp_{cls.split('_')[0]}.pdf"), dpi=300, bbox_inches="tight")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "fields":
    for f in (stress_hand,):                                  # load_ramp, stress_generated: not in the paper
        try:
            f()
            print("wrote", f.__name__)
        except Exception as ex:                                  # noqa: BLE001
            import traceback
            traceback.print_exc()
            print("FAILED", f.__name__)


def case_no(cls="G_nh_stepped_plate", arch="deeponet"):
    """Case study (illustration, local CPU rerun with the round-Z recipe and the H1 loss): for the median and the
    worst test sample, the reference von Mises stress, the operator's von Mises stress and the pointwise displacement
    error relative to the largest reference displacement."""
    from matplotlib.colors import LogNorm
    base = os.path.join(ROOT, "paper", "platform_paper", "case")
    P_ = np.load(os.path.join(base, f"{cls}_{arch}_pred.npz"))
    R = json.load(open(os.path.join(base, f"{cls}_{arch}.json")))
    z = np.load(os.path.join(VA, "no_runs", cls, "test.npz"))
    err = np.array([r["rel_L2"] for r in R["rows"]])
    idx = [int(R["rows"][int(np.argsort(err)[len(err) // 2])]["i"]), int(R["rows"][int(np.argmax(err))]["i"])]
    fig, axs = plt.subplots(2, 3, figsize=(7.0, 3.2))
    for row, i in enumerate(idx):
        x, e, u = z[f"nodes_{i}"], z[f"elements_{i}"], z[f"u_{i}"]
        up = P_[f"pred_{i}"]
        mu, lam = _material(cls, z["params"][i])
        vr, vp = von_mises(x, e, u, mu, lam), von_mises(x, e, up, mu, lam)
        norm = LogNorm(max(np.percentile(vr, 1), 1e-6), max(vr.max(), vp.max()))
        lab = "median" if row == 0 else "worst"
        t1 = _field_panel(axs[row, 0], x, e, vr, f"reference FEM ({lab} sample)", norm=norm)
        _field_panel(axs[row, 1], x, e, vp, "DeepONet, $H^1$ loss", norm=norm)
        d = np.linalg.norm(up - u, axis=1)[e[:, :3]].mean(1) / np.linalg.norm(u, axis=1).max()
        t3 = _field_panel(axs[row, 2], x, e, 100 * d, f"displacement error (%), rel. $L^2$ {100 * err[R['rows'].index(next(r for r in R['rows'] if r['i'] == i))]:.2f}%",
                          cmap="viridis")
        for t, a in ((t1, axs[row, 1]), (t3, axs[row, 2])):
            cb = fig.colorbar(t, ax=a, fraction=0.04, pad=0.02)
            cb.ax.tick_params(labelsize=5)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, f"case_{cls.split('_')[0]}_{arch}.pdf"), dpi=300)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "case":
    case_no(*(sys.argv[2:4] if len(sys.argv) > 3 else ()))
    print("wrote case")


# ----------------------------------------------------------------------------------- stored samples, one class per figure
LOADKEY = ("F", "tx", "ty", "load")


def _outline(x, e):
    """Boundary edges of the vertex triangulation of a P2 mesh (edges that belong to one triangle only)."""
    t = e[:, :3]
    ed = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    u, c = np.unique(ed, axis=0, return_counts=True)
    return u[c == 1]


def _names(cls):
    from omar_pfem.verification_agent import dataset_platform as P
    key = {"class_A": "A_nh_plate_hole"}.get(cls, cls)
    return list(P.CLASSES[key]["names"]) if key in P.CLASSES else None


def class_samples(k, cls, n_show=4):
    """Four stored test samples of one hand-made class (test.npz of the run, nothing re-solved), ordered by the
    magnitude of the load parameter. Top row: deformed configuration coloured by the displacement magnitude, the
    undeformed boundary in grey. Bottom row: von Mises stress on the deformed configuration. One colour scale per
    row, one deformation scale per figure (stated in the title)."""
    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection
    z = np.load(os.path.join(VA, "no_runs", cls, "test.npz"))
    P_ = z["params"]
    names = _names(cls)
    lk = next(i for i, nm in enumerate(names) if nm in LOADKEY)
    order = np.argsort(np.abs(P_[:, lk]))
    pick = [int(order[int(round(q * (len(order) - 1)))]) for q in np.linspace(0, 1, n_show)]
    S = []
    for i in pick:
        x, e, u = z[f"nodes_{i}"], z[f"elements_{i}"], z[f"u_{i}"]
        mu, lam = _material(cls, P_[i])
        S.append((i, x, e, u, np.linalg.norm(u, axis=1), von_mises(x, e, u, mu, lam)))
    size = max(np.ptp(s[1], axis=0).max() for s in S)
    umax = max(s[4].max() for s in S)
    mag = 1.0 if umax >= 0.02 * size else float(10 ** np.floor(np.log10(0.05 * size / umax)))
    allp = np.concatenate([np.concatenate([s[1], s[1] + mag * s[3]]) for s in S])
    lo, hi = allp.min(0), allp.max(0)
    pad = 0.03 * (hi - lo).max()
    asp = (hi[1] - lo[1] + 2 * pad) / (hi[0] - lo[0] + 2 * pad)
    wide = asp < 0.45                                   # long slender bodies: one sample per row
    if wide:
        fig, axs = plt.subplots(n_show, 2, figsize=(7.0, n_show * 3.1 * asp + 0.8), squeeze=False)
        axs = axs.T
    else:
        w = 6.4 / n_show
        fig, axs = plt.subplots(2, n_show, figsize=(7.0, 2 * w * asp + 0.9), squeeze=False)
    from matplotlib.colors import LogNorm, Normalize
    nu_ = Normalize(0, umax)
    vms = np.concatenate([s[5] for s in S])
    nv = LogNorm(max(np.percentile(vms, 1), 1e-8), vms.max())
    for j, (i, x, e, u, m, vm) in enumerate(S):
        xd = x + mag * u
        tri = mtri.Triangulation(xd[:, 0], xd[:, 1], e[:, :3])
        ob = _outline(x, e)
        for r, ax in enumerate(axs[:, j]):
            ax.add_collection(LineCollection(x[ob], colors="0.6", lw=0.5, zorder=3))
            if r == 0:
                t0 = ax.tripcolor(tri, m, shading="gouraud", cmap="viridis", norm=nu_, rasterized=True)
            else:
                t1 = ax.tripcolor(tri, facecolors=vm, cmap="magma", norm=nv, edgecolors="face", lw=0.05, rasterized=True)
            ax.set_xlim(lo[0] - pad, hi[0] + pad)
            ax.set_ylim(lo[1] - pad, hi[1] + pad)
            ax.set_aspect("equal")
            ax.axis("off")
        kv = [f"{nm} = {v:.3g}" for nm, v in zip(names, P_[i])]
        if wide:
            axs[0, j].set_title(f"test sample {i}: " + ", ".join(kv), fontsize=6, pad=2, loc="left")
            continue
        axs[0, j].set_title(f"test sample {i}\n" + ", ".join(kv[:2]) + "\n" + ", ".join(kv[2:]), fontsize=5.5, pad=2)
    for t, row, lab in ((t0, axs[0], "$|u|$"), (t1, axs[1], "von Mises stress")):
        cb = (fig.colorbar(t, ax=list(row), orientation="horizontal", fraction=0.05, pad=0.02, aspect=30) if wide else
              fig.colorbar(t, ax=list(row), fraction=0.02, pad=0.01))
        cb.ax.tick_params(labelsize=5)
        cb.set_label(lab, fontsize=6)
    lv = int(z["level"]) if "level" in z.files else None
    fig.suptitle(f"Class {k} ({NAMES[k]}), reference mesh level {lv}: samples ordered by |{names[lk]}|; "
                 f"deformation {'at true scale' if mag == 1 else f'magnified x{mag:g}'}; grey = undeformed boundary",
                 fontsize=7, y=0.995)
    fig.savefig(os.path.join(OUT, f"samples_{k}.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def generated_samples():
    """One stored test sample of each generated class whose test set is in the repository (first test sample):
    deformed configuration coloured by the displacement magnitude, undeformed boundary in grey."""
    import matplotlib.tri as mtri
    from matplotlib.collections import LineCollection
    cls = [c for c in sorted(os.listdir(os.path.join(VA, "no_runs"))) if c.startswith("X") and
           os.path.exists(os.path.join(VA, "no_runs", c, "test.npz"))][:12]
    nc = 4
    nr = int(np.ceil(len(cls) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(7.0, 1.45 * nr))
    for ax, c in zip(axs.ravel(), cls):
        z = np.load(os.path.join(VA, "no_runs", c, "test.npz"))
        x, e, u = z["nodes_0"], z["elements_0"], z["u_0"]
        m = np.linalg.norm(u, axis=1)
        size = np.ptp(x, axis=0).max()
        mag = 1.0 if m.max() >= 0.02 * size else float(10 ** np.floor(np.log10(0.05 * size / m.max())))
        xd = x + mag * u
        tri = mtri.Triangulation(xd[:, 0], xd[:, 1], e[:, :3])
        tc = ax.tripcolor(tri, m, shading="gouraud", cmap="viridis")
        ax.add_collection(LineCollection(x[_outline(x, e)], colors="0.6", lw=0.5, zorder=3))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{c.split('_')[0]}, level {int(z['level'])}" + ("" if mag == 1 else f", x{mag:g}"), fontsize=6, pad=2)
        cb = fig.colorbar(tc, ax=ax, orientation="horizontal", fraction=0.06, pad=0.03, aspect=25)
        cb.ax.tick_params(labelsize=5)
        cb.locator = matplotlib.ticker.MaxNLocator(4)
        cb.update_ticks()
        cb.set_label("$|u|$", fontsize=5, labelpad=1)
    for ax in axs.ravel()[len(cls):]:
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, "samples_generated.pdf"), dpi=300)
    plt.close(fig)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "samples":
    for k, cls in HAND:
        class_samples(k, cls)
        print("wrote samples", k)
    generated_samples()
    print("wrote samples_generated")


# ----------------------------------------------------------------------------------- GPU timings (stored runs)
def gpu_solver():
    """One linear solve of the tangent system on the GPU (cuDSS, A100) and on the CPU (PARDISO, 8 threads), from
    gpu_timing_runs/claim.json: (a) factorisation + solve time against unknowns; (b) the ratio CPU/GPU."""
    R = [r for r in json.load(open(os.path.join(VA, "gpu_timing_runs", "claim.json")))["rows"] if "cudss" in r]
    n = np.array([r["n_dof"] for r in R], float)
    tp = np.array([r["pardiso"]["factorization"] + r["pardiso"]["solve"] for r in R])
    tg = np.array([r["cudss"]["factorization"] + r["cudss"]["solve"] for r in R])
    ap = np.array([r["pardiso"]["analysis"] for r in R])
    ag = np.array([r["cudss"]["analysis"] for r in R])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    ax = axs[0]
    ax.loglog(n, tp, "o", color=C3, ms=3.5, label="CPU, PARDISO (8 threads)")
    ax.loglog(n, tg, "s", color=C1, ms=3.5, label="GPU, cuDSS (A100)")
    ax.set_xlabel("unknowns of the linear system")
    ax.set_ylabel("factorisation + solve time (s)")
    ax.set_title("(a) one Newton step, numeric phases", fontsize=8)
    ax.legend(frameon=False, fontsize=6)
    ax = axs[1]
    ax.semilogx(n, tp / tg, "s", color=C1, ms=3.5, label="factorisation + solve")
    ax.semilogx(n, (tp + ap) / (tg + ag), "o", mfc="none", color=C2, ms=3.5, label="including symbolic analysis")
    ax.axhline(1, color="k", lw=0.5)
    ax.set_xlabel("unknowns of the linear system")
    ax.set_ylabel("CPU time / GPU time")
    ax.set_title("(b) GPU speed-up (above 1: GPU faster)", fontsize=8)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gpu_solver.pdf"))
    plt.close(fig)


def gpu_reference():
    """Seconds per sample at the reference level of every class with a reference-level timing
    (gpu_timing_runs/reference.json): the original reference solver, the optimised CPU implementation and the
    optimised GPU implementation; (a) hand-made classes, (b) all classes against unknowns."""
    R = json.load(open(os.path.join(VA, "gpu_timing_runs", "reference.json")))["rows"]
    hand = [r for r in R if not r["class"].startswith("X")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axs[0]
    y = np.arange(len(hand))
    lab = {"class_A": "A"}
    for off, key, col, nm in ((-0.27, "ref", C3, "reference solver (CPU)"), (0, "fast_p2_cpu", C2, "optimised, CPU"),
                              (0.27, "fast_p2_cudss", C1, "optimised, GPU (cuDSS)")):
        v = [r["reference_cpu_seconds_per_sample"] if key == "ref" else r[key]["seconds_per_sample"] for r in hand]
        ax.barh(y + off, v, height=0.26, color=col, label=nm)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{lab.get(r['class'], r['class'][0])} ({r['fast_p2_cpu']['n_dof']:,} unknowns)" for r in hand], fontsize=6)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("seconds per sample (reference level)")
    ax.set_title("(a) hand-made classes", fontsize=8)
    ax.legend(frameon=False, fontsize=5.5, loc="lower right")
    ax = axs[1]
    n = np.array([r["fast_p2_cpu"]["n_dof"] for r in R])
    for key, col, mk in (("ref", C3, "o"), ("fast_p2_cpu", C2, "^"), ("fast_p2_cudss", C1, "s")):
        v = [r["reference_cpu_seconds_per_sample"] if key == "ref" else r[key]["seconds_per_sample"] for r in R]
        ax.loglog(n, v, mk, color=col, ms=3)
    sp = np.array([r["reference_cpu_seconds_per_sample"] / r["fast_p2_cudss"]["seconds_per_sample"] for r in R])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("unknowns at the reference level")
    ax.set_ylabel("seconds per sample")
    ax.set_title(f"(b) all {len(R)} classes; GPU vs reference: x{sp.min():.0f}-x{sp.max():.0f}", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gpu_reference.pdf"))
    plt.close(fig)


def gpu_batch():
    """Seconds per sample against the mesh level for the 24 generated classes of round NG (ng_runs/*/bench.json):
    optimised CPU and GPU with 1, 5 and 10 samples solved together; median over the classes, band = 25-75%."""
    import glob
    B = [json.load(open(f))["rows"] for f in sorted(glob.glob(os.path.join(VA, "ng_runs", "*", "bench.json")))]
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    for impl, bt, col, ls, nm in (("fast_p2_cpu", 1, C3, "o-", "CPU"), ("fast_p2_cudss", 1, C1, "s-", "GPU, 1 at a time"),
                                  ("fast_p2_cudss", 5, "#2e75b6", "s--", "GPU, batch of 5"),
                                  ("fast_p2_cudss", 10, "#9dc3e6", "s:", "GPU, batch of 10")):
        lv = sorted({r["n"] for rows in B for r in rows if r["impl"] == impl and r["batch"] == bt})
        q = np.array([np.percentile([r["seconds_per_sample"] for rows in B for r in rows
                                     if r["impl"] == impl and r["batch"] == bt and r["n"] == n], [25, 50, 75]) for n in lv])
        ax.semilogy(lv, q[:, 1], ls, color=col, ms=3, lw=1, label=nm)
        ax.fill_between(lv, q[:, 0], q[:, 2], color=col, alpha=0.15, lw=0)
    lv = sorted({r["n"] for rows in B for r in rows if r["impl"] == "fast_p2_cpu"})
    nd = [np.median([r["n_dof_mean"] for rows in B for r in rows if r["impl"] == "fast_p2_cpu" and r["n"] == n]) for n in lv]
    ax.set_xticks(lv)
    ax.set_xticklabels([f"{n}\n{d:,.0f}" for n, d in zip(lv, nd)], fontsize=6)
    ax.set_xlabel("mesh level n  /  median unknowns")
    ax.set_ylabel("seconds per sample")
    ax.set_title(f"{len(B)} generated classes, median and 25-75%", fontsize=7)
    ax.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gpu_batch.pdf"))
    plt.close(fig)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "gpu":
    for f in (gpu_solver, gpu_reference, gpu_batch):
        f()
        print("wrote", f.__name__)


# ----------------------------------------------------------------------------------- stored operator predictions (after "go.sh figs")
def pred_case(k, cls, src):
    """Median and worst test sample (by the Transolver-FiLM displacement error) of one hand-made class, from the stored
    predictions of the final runs (seed 0, H1 loss) in src/no_zoo_runs/final/<cls>/: von Mises stress of the reference,
    of Transolver-FiLM and of DeepONet (one logarithmic scale per row), and the Transolver-FiLM displacement error in %
    of the largest reference displacement."""
    from matplotlib.colors import LogNorm
    fin = os.path.join(src, "no_zoo_runs", "final", cls)
    ops = [("transolver_film", "Transolver-FiLM"), ("deeponet", "DeepONet")]
    P = {a: np.load(os.path.join(fin, f"{a}_l2h1_seed0_pred.npz")) for a, _ in ops}
    R = {a: {r["i"]: r["rel_L2"] for r in json.load(open(os.path.join(VA, "no_zoo_runs", "final", cls, f"{a}_l2h1_seed0.json")))["rows"]}
         for a, _ in ops}
    z = np.load(os.path.join(VA, "no_runs", cls, "test.npz"))
    ids = sorted(R["transolver_film"], key=R["transolver_film"].get)
    pick = [("median", ids[len(ids) // 2]), ("worst", ids[-1])]
    x0 = z[f"nodes_{pick[0][1]}"]
    asp = np.ptp(x0[:, 1]) / np.ptp(x0[:, 0])
    wide = asp < 0.45
    if wide:                                   # slender body: one row per field, one column per sample
        fig, A = plt.subplots(4, 2, figsize=(7.0, 4 * 3.3 * asp + 1.0), squeeze=False)
        axs = A.T
    else:
        fig, axs = plt.subplots(2, 4, figsize=(7.0, 2 * 1.65 * max(asp, 0.6) + 1.1), squeeze=False,
                                gridspec_kw={"hspace": 0.75})
    for row, (lab, i) in enumerate(pick):
        x, e, u = z[f"nodes_{i}"], z[f"elements_{i}"], z[f"u_{i}"]
        mu, lam = _material(cls, z["params"][i])
        vr = von_mises(x, e, u, mu, lam)
        vp = {a: von_mises(x, e, P[a][f"pred_{i}"], mu, lam) for a, _ in ops}
        # colour scale from the reference: 1st to 99.5th percentile (the singular peak is shown as "above")
        norm = LogNorm(max(np.percentile(vr, 1), 1e-8), np.percentile(vr, 99.5))
        t = _field_panel(axs[row, 0], x, e, vr, f"reference ({lab}, no. {i})", norm=norm, deform=u)
        for j, (a, nm) in enumerate(ops):
            _field_panel(axs[row, j + 1], x, e, vp[a], f"{nm}, error {100 * R[a][i]:.2f}%", norm=norm,
                         deform=P[a][f"pred_{i}"])
        d = np.linalg.norm(P["transolver_film"][f"pred_{i}"] - u, axis=1)[e[:, :3]].mean(1) / np.linalg.norm(u, axis=1).max()
        t3 = _field_panel(axs[row, 3], x, e, 100 * d, "FiLM $|u-u_h|$ (% of max $|u|$)", cmap="viridis", deform=u)
        kw = dict(orientation="horizontal", fraction=0.08, pad=0.04, aspect=25) if not wide else dict(fraction=0.03, pad=0.02)
        cb = fig.colorbar(t, ax=list(axs[row, :3]), extend="max", **kw)
        cb.ax.tick_params(labelsize=5)
        cb.set_label("von Mises stress", fontsize=5.5, labelpad=1)
        cb = fig.colorbar(t3, ax=axs[row, 3], **kw)
        cb.ax.tick_params(labelsize=5)
        cb.locator = matplotlib.ticker.MaxNLocator(4)
        cb.update_ticks()
    fig.suptitle(f"Class {k} ({NAMES[k]}): stored predictions of the final runs (seed 0, $H^1$ loss), "
                 "median and worst test sample of Transolver-FiLM", fontsize=7)
    fig.savefig(os.path.join(OUT, f"pred_{k}.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def bodies3d_stored(src):
    """The six 3D bodies: first stored test sample of src/no_runs3d/<cls>/test.npz, displacement magnitude on the
    deformed boundary surface (true scale)."""
    tmp = os.path.join(src, "_bodies3d")
    os.makedirs(tmp, exist_ok=True)
    if os.path.isdir(os.path.join(src, "figs3d")):                      # first samples packed by "go.sh figs"
        for f in os.listdir(os.path.join(src, "figs3d")):
            z = np.load(os.path.join(src, "figs3d", f))
            np.savez(os.path.join(tmp, f), x=z["nodes"], e=z["elements"], u=z["u"])
        return bodies3d(tmp)
    for cls in os.listdir(os.path.join(src, "no_runs3d")):
        f = os.path.join(src, "no_runs3d", cls, "test.npz")
        if os.path.exists(f):
            z = np.load(f)
            np.savez(os.path.join(tmp, cls + ".npz"), x=z["nodes_0"], e=z["elements_0"], u=z["u_0"])
    bodies3d(tmp)


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[1] == "preds":
    for k, cls in HAND:
        try:
            pred_case(k, cls, sys.argv[2])
            print("wrote pred", k)
        except FileNotFoundError as ex:
            print("missing", k, ex.filename)
    if any(os.path.isdir(os.path.join(sys.argv[2], d)) for d in ("figs3d", "no_runs3d")):
        bodies3d_stored(sys.argv[2])
        print("wrote bodies3d from stored test samples")
