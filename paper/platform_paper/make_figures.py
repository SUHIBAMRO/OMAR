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
    """Zero-shot inference on meshes at half and twice the reference resolution: median change of the error."""
    d = json.load(open(os.path.join(VA, "no_zoo_resolution.json")))["inference"]
    archs = [a for a in ARCH_LABEL if a in d]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    y = np.arange(len(archs))
    for side, col, off in (("coarser", C2, -0.15), ("finer", C1, 0.15)):
        med = [100 * np.median([v for v in d[a].get(side, {}).values() if v is not None]) if d[a].get(side) else np.nan
               for a in archs]
        ax.barh(y + off, med, height=0.3, color=col, label=f"{side} inference mesh")
    ax.set_yticks(y)
    ax.set_yticklabels([ARCH_LABEL[a] for a in archs], fontsize=6)
    ax.set_xscale("symlog", linthresh=10)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("median change of the test error (%)")
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "meshdep.pdf"))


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
        cm = plt.cm.viridis((m - m.min()) / (np.ptp(m) + 1e-30))
        pc = Poly3DCollection(xd[bnd], facecolors=cm, edgecolors=(1, 1, 1, 0.15), linewidths=0.05)
        ax.add_collection3d(pc)
        lo, hi = xd.min(0), xd.max(0)
        c, r = (lo + hi) / 2, (hi - lo).max() / 2
        ax.set_xlim(c[0] - r, c[0] + r)
        ax.set_ylim(c[1] - r, c[1] + r)
        ax.set_zlim(c[2] - r, c[2] + r)
        ax.view_init(elev=22, azim=-58)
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
    tc = ax.tripcolor(tri, facecolors=val, cmap=cmap, norm=norm, edgecolors="none")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=7, pad=2)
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
    for f in (stress_hand, stress_generated, load_ramp):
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
